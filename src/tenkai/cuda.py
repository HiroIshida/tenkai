"""CUDA collision functions, batch kernels and planner sources."""

from collections.abc import Iterator, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass

from tenkai._paths import TEMPLATES as TEMPLATES
from tenkai.codegen.emitter import DagEmitter as DagEmitter
from tenkai.codegen.emitter import Options as Options
from tenkai.codegen.emitter import generate_centers_kernel as generate_centers_kernel
from tenkai.codegen.emitter import generate_fk_kernel as generate_fk_kernel
from tenkai.codegen.emitter import node_expression as node_expression
from tenkai.codegen.emitter import number as number
from tenkai.codegen.emitter import template as template
from tenkai.dag import Constant, Input, Trig, dependencies
from tenkai.ids import JointId, NodeId
from tenkai.layout import SCENE_STRUCTS, cpp_layout_asserts
from tenkai.modeling import (
    CollisionDag,
    KinematicModel,
    SelfCollisionRules,
    Sphere,
    collision_expressions,
)
from tenkai.scheduling import Evaluate, schedule
from tenkai.sdf import SpecializationType, geometry_type_mask


@dataclass(frozen=True)
class CollisionMode:
    """Source text that differs between scalar and warp-cooperative collision functions."""

    template_header: str
    mask_parameter: str
    lane_exit: str  # A lane returns as soon as it collides.
    vote: str  # Warp-wide return; every lane of the mask must have rejoined first.
    typed_counts: bool


SCALAR = CollisionMode(
    template_header="",
    mask_parameter="",
    lane_exit="    if (collision) return true;\n",
    vote="",
    typed_counts=False,
)
WARP = CollisionMode(
    template_header="template <bool Cooperative = false, unsigned Types = tenkai_f32::AllTypes>\n",
    mask_parameter=", unsigned mask = 0xffffffffu",
    lane_exit="    if (!Cooperative && collision) return true;\n",
    vote="    if (Cooperative && __any_sync(mask, collision)) return true;\n",
    typed_counts=True,
)


class CollisionBody:
    """Caller-side collision source.

    A value is computed where it is first needed and forgotten when the block
    that defined it closes, so skipped branches skip its arithmetic and it is
    live only while used.
    """

    def __init__(self, geometry: CollisionDag, options: Options) -> None:
        self.dag = geometry.dag
        self.lines: list[str] = []
        self.defined: set[NodeId] = set()
        # A live budget fixes the evaluation order chosen by the scheduler.
        self.order: dict[NodeId, int] | None = None
        if options.live_budget is not None:
            outputs = [node for center in geometry.centers for node in center]
            for link, pose in geometry.poses.items():
                outputs.extend((*pose.translation, *pose.rotation))
                if link in geometry.bounds:
                    outputs.extend(geometry.bounds[link].center)
            steps = schedule(self.dag, outputs, options.live_budget).steps
            self.order = {
                step.node: i for i, step in enumerate(steps) if isinstance(step, Evaluate)
            }

    def point(self, nodes: Sequence[NodeId]) -> str:
        self.define(nodes)
        return point_expression(nodes)

    def define(self, nodes: Sequence[NodeId]) -> None:
        needed: set[NodeId] = set()
        pending = list(nodes)
        while pending:
            node = pending.pop()
            if node not in needed and node not in self.defined:
                needed.add(node)
                pending.extend(dependencies(self.dag.nodes[node]))
        # Node ids are already topological: a node is pushed after its operands.
        for node in sorted(needed, key=self.order.__getitem__ if self.order else None):
            self.lines.append(
                f"    const float v{node} = {node_expression(self.dag, node, 'q')};\n"
            )
        self.defined |= needed

    @contextmanager
    def block(self, opening: str) -> Iterator[None]:
        self.lines.append(opening)
        defined = self.defined.copy()
        yield
        self.defined = defined
        self.lines.append("    }\n")


class CollisionLeaves:
    """Sphere tests as device functions of their required inputs.

    Sphere centers are computed inside the leaf, so they never occupy registers
    in the caller. Leaves are shared by every collision function of a source.
    """

    def __init__(self, geometry: CollisionDag, cached_inputs: tuple[NodeId, ...] = ()) -> None:
        self.geometry = geometry
        self.cached_inputs = cached_inputs
        self.parameters: dict[str, list[NodeId]] = {}
        self.definitions: list[str] = []

    def obstacle(self, kind: str, spheres: Sequence[int], body: CollisionBody) -> str:
        name = f"tenkai_leaf_{kind.lower()}_" + "_".join(map(str, spheres))
        if name not in self.parameters:
            tests = "".join(
                f"    collision |= tenkai_f32::intersects(obstacle, {self.center(i)}, "
                f"{self.radius(i)});\n"
                for i in spheres
            )
            parameter = f"const tenkai_f32::{kind}& obstacle"
            self.define(name, spheres, parameter, tests, self.poses(spheres))
        return self.call(name, ["obstacle"], body)

    def self_pair(
        self, first: int, second: int, a: Sequence[int], b: Sequence[int], body: CollisionBody
    ) -> str:
        name = f"tenkai_leaf_self_{first}_{second}"
        if name not in self.parameters:
            tests = "".join(
                f"    {{ const tenkai_f32::Sphere self_sphere = {{{self.center(i)}, "
                f"{self.radius(i)}}};\n"
                + "".join(
                    f"    collision |= tenkai_f32::intersects(self_sphere, {self.center(j)}, "
                    f"{self.radius(j)});\n"
                    for j in b
                )
                + "    if (collision) return true;\n    }\n"
                for i in a
            )
            # Recomputing poses inside the leaf keeps them out of the caller.
            self.define(name, [*a, *b], "", tests, set(self.cached_inputs))
        return self.call(name, [], body)

    def center(self, sphere: int) -> str:
        return point_expression(self.geometry.centers[sphere])

    def radius(self, sphere: int) -> str:
        return number(self.geometry.spheres[sphere].radius) + "f"

    def poses(self, spheres: Sequence[int]) -> set[NodeId]:
        poses: set[NodeId] = set()
        for sphere in spheres:
            pose = self.geometry.poses[self.geometry.spheres[sphere].link_index]
            poses.update((*pose.translation, *pose.rotation))
        return poses

    def define(
        self,
        name: str,
        spheres: Sequence[int],
        parameter: str,
        tests: str,
        poses: set[NodeId],
    ) -> None:
        """Define a leaf of the given pose values and joint inputs."""
        dag = self.geometry.dag

        inputs: list[NodeId] = []
        lines: list[str] = []
        visited: set[NodeId] = set()

        def emit(index: NodeId) -> None:
            if index in visited:
                return
            visited.add(index)
            node = dag.nodes[index]
            if not isinstance(node, Constant) and (index in poses or isinstance(node, Input)):
                inputs.append(index)
                return
            for dependency in dependencies(node):
                emit(dependency)
            lines.append(f"    const float v{index} = {node_expression(dag, index, 'q')};\n")

        for sphere in spheres:
            for node in self.geometry.centers[sphere]:
                emit(node)

        parameters = [parameter] if parameter else []
        parameters.extend(f"float v{node}" for node in inputs)
        self.parameters[name] = inputs
        self.definitions.append(
            f"\n__device__ __noinline__ bool {name}({', '.join(parameters)}) {{\n"
            "    bool collision = false;\n"
            f"{''.join(lines)}{tests}"
            "    return collision;\n}\n"
        )

    def call(self, name: str, arguments: list[str], body: CollisionBody) -> str:
        """Define the leaf's pose arguments in the caller and return the call."""
        inputs = self.parameters[name]
        body.define(inputs)
        arguments.extend(f"v{node}" for node in inputs)
        return f"    collision |= {name}({', '.join(arguments)});\n"


def collision_definition(name: str, qualifier: str, body: str, mode: CollisionMode) -> str:
    return (
        f"\n{mode.template_header}__device__ {qualifier} bool {name}(\n"
        "    const float* q, tenkai_f32::Scene scene, "
        f"uint32_t environment_id{mode.mask_parameter}) {{\n"
        f"{body}}}\n"
    )


def collision_function(
    name: str,
    geometry: CollisionDag,
    spheres: Sequence[int],
    leaves: CollisionLeaves,
    options: Options,
    qualifier: str,
    mode: CollisionMode = SCALAR,
) -> str:
    if not spheres and not geometry.rules.self_pairs:
        return collision_definition(name, qualifier, "    return false;\n", mode)

    body = CollisionBody(geometry, options)
    body.lines.append(
        "    const tenkai_f32::Environment environment = scene.environments[environment_id];\n"
        "    bool collision = false;\n"
    )
    if mode == WARP:
        body.define(leaves.cached_inputs)
    link_collision_body(body, geometry, spheres, leaves, options, mode)
    self_collision_body(body, geometry, leaves, mode)
    source = "".join(body.lines) + "    return collision;\n"
    if mode.vote:
        # Half the votes save collectives; hits stay OR-ed into the return
        # value, which the caller votes on.
        first, *rest = source.split(mode.vote)
        source = first + "".join(mode.vote * (i % 2) + part for i, part in enumerate(rest))
    return collision_definition(name, qualifier, source, mode)


def link_collision_body(
    body: CollisionBody,
    geometry: CollisionDag,
    spheres: Sequence[int],
    leaves: CollisionLeaves,
    options: Options,
    mode: CollisionMode,
) -> None:
    links: dict[int, list[int]] = {}
    for index in spheres:
        link = geometry.spheres[index].link_index
        if link not in geometry.rules.self_only_links:
            links.setdefault(link, []).append(index)

    for link, indices in links.items():
        bound = geometry.bounds.get(link)
        with body.block("    {\n"):
            if bound is not None:
                body.lines.append(
                    f"    const tenkai_f32::Sphere enclosing = {{{body.point(bound.center)}, "
                    f"{number(bound.sphere.radius)}f}};\n"
                )

            for primitive, field in (
                ("Box", "boxes"),
                ("Sphere", "spheres"),
                ("Cylinder", "cylinders"),
                ("Ground", "grounds"),
            ):
                if primitive == "Ground":
                    if not options.ground:
                        continue
                    opening = "    {\n"
                    index_expression = "environment_id"
                else:
                    count = f"environment.{field}.count"
                    if mode.typed_counts:
                        count = f"(Types & tenkai_f32::{primitive}Type ? {count} : 0)"
                    opening = (
                        "#ifdef __CUDACC__\n"
                        "    #pragma unroll 1\n"
                        "#endif\n"
                        f"    for (size_t i = 0; i < {count}; ++i) {{\n"
                    )
                    index_expression = f"environment.{field}.offset + i"

                with body.block(opening):
                    body.lines.append(
                        f"    const tenkai_f32::{primitive}& obstacle = "
                        f"scene.{field}[{index_expression}];\n"
                    )
                    gate = (
                        "    if (tenkai_f32::may_intersect(obstacle, enclosing)) {\n"
                        if bound is not None
                        else "    {\n"
                    )
                    with body.block(gate):
                        for start in range(0, len(indices), options.sphere_batch_size):
                            batch = indices[start : start + options.sphere_batch_size]
                            body.lines.append(leaves.obstacle(primitive, batch, body))
                            body.lines.append(mode.lane_exit)
            # All obstacle traversals rejoin before voting with the caller's mask.
            body.lines.append(mode.vote)


def point_expression(nodes: Sequence[NodeId]) -> str:
    return "{" + ", ".join(f"v{node}" for node in nodes) + "}"


def self_collision_body(
    body: CollisionBody, geometry: CollisionDag, leaves: CollisionLeaves, mode: CollisionMode
) -> None:
    pairs = geometry.rules.self_pairs
    links = dict.fromkeys(link for pair in pairs for link in pair)
    members = {
        link: [i for i, sphere in enumerate(geometry.spheres) if sphere.link_index == link]
        for link in links
    }

    def enclosing(link: int) -> str:
        bound = geometry.bounds.get(link)
        if bound is not None:
            return (
                f"tenkai_f32::Sphere{{{body.point(bound.center)}, {number(bound.sphere.radius)}f}}"
            )
        first = members[link][0]
        center = body.point(geometry.centers[first])
        return f"tenkai_f32::Sphere{{{center}, {number(geometry.spheres[first].radius)}f}}"

    # Moving-only filters cover external obstacles.
    # Every self pair remains active, including pairs with a fixed link.
    for a, b in pairs:
        first, second = enclosing(a), enclosing(b)
        with body.block(f"    if (tenkai_f32::may_intersect({first}, {second})) {{\n"):
            body.lines.extend(
                (leaves.self_pair(a, b, members[a], members[b], body), mode.lane_exit)
            )
        # All lanes rejoin after their broad-phase branch before voting.
        body.lines.append(mode.vote)


def generate_collision_function(
    kin: KinematicModel,
    spheres: Sequence[Sphere],
    options: Options = Options(),
    *,
    rules: SelfCollisionRules = SelfCollisionRules(),
) -> str:
    geometry = collision_expressions(kin, spheres, options.optimization, rules)
    leaves = CollisionLeaves(geometry)
    function = collision_function(
        "tenkai_collision_one",
        geometry,
        range(len(spheres)),
        leaves,
        options,
        "inline",
    )
    source = template("collision/sdf.cuh", (("HAS_GROUND", str(options.ground).lower()),))
    # Standalone collision source embeds its dependencies.
    source += template("collision/broad.cuh").replace('#include "sdf.cuh"\n', "")
    return source + "".join(leaves.definitions) + function


def collision_kernel(kin: KinematicModel, spheres: Sequence[Sphere]) -> str:
    configuration = "configurations"
    if kin.joints:
        configuration = f"configurations + batch * {len(kin.joints)}"

    collision = "false"
    if spheres:
        collision = f"tenkai_collision_one({configuration}, scene, environment_ids[batch])"

    return template(
        "collision/batch_kernel.cuh",
        (("COLLISION", collision),),
    )


def generate_collision_kernel(
    kin: KinematicModel,
    spheres: Sequence[Sphere],
    options: Options = Options(),
    *,
    rules: SelfCollisionRules = SelfCollisionRules(),
) -> str:
    source = generate_collision_function(kin, spheres, options, rules=rules)
    return source + collision_kernel(kin, spheres)


def scene_sources(model_header: str) -> dict[str, str]:
    return {
        "device_buffer.cuh": template("device_buffer.cuh"),
        "scene.cuh": template("scene.cuh", [("MODEL_HEADER", model_header)]),
    }


def _collision_runtime(kin: KinematicModel, model_header: str) -> dict[str, str]:
    return {
        **scene_sources(model_header),
        "collision/bindings.cuh": template("collision/bindings.cuh", [("FK_DOF", len(kin.joints))]),
    }


def collision_bindings(kin: KinematicModel) -> dict[str, str]:
    return {
        **_collision_runtime(kin, "collision.cuh"),
        "collision/bindings.cu": template(
            "collision/bindings.cu", [("LAYOUT_ASSERTS", cpp_layout_asserts(SCENE_STRUCTS))]
        ),
    }


def generate_rrt_sources(
    kin: KinematicModel,
    spheres: Sequence[Sphere],
    controls: Sequence[int],
    options: Options = Options(),
    *,
    rules: SelfCollisionRules = SelfCollisionRules(),
    specialize_types: Set[SpecializationType] | None = None,
) -> dict[str, str]:
    """Return relative paths and source text for a model-specific native planner."""
    if not controls:
        raise ValueError("RRT requires at least one controlled joint")
    if any(not 0 <= i < len(kin.joints) for i in controls):
        raise ValueError("RRT control index exceeds FK joint count")
    if len(set(controls)) != len(controls):
        raise ValueError("duplicate RRT control index")

    geometry = collision_expressions(kin, spheres, options.optimization, rules)
    dependent = geometry.dag.depends_on_inputs([JointId(index) for index in controls])
    moving = [
        index
        for index, center in enumerate(geometry.centers)
        if any(dependent[node] for node in center)
    ]

    def collision_sources(cached_inputs: tuple[NodeId, ...]) -> str:
        leaves = CollisionLeaves(geometry, cached_inputs)
        functions = collision_function(
            "tenkai_collision_one",
            geometry,
            range(len(spheres)),
            leaves,
            options,
            "__noinline__",
        )
        functions += collision_function(
            "tenkai_collision_moving", geometry, moving, leaves, options, "__forceinline__", WARP
        )
        return "".join(leaves.definitions) + functions

    # Sharing full poses would keep too many values live in the caller.
    needed = geometry.dag.required_nodes([node for center in geometry.centers for node in center])
    trigonometry = tuple(
        NodeId(i)
        for i, node in enumerate(geometry.dag.nodes)
        if needed[i] and isinstance(node, Trig)
    )

    replacements: list[tuple[str, str | int]] = [
        ("HAS_GROUND", str(options.ground).lower()),
        ("LAYOUT_ASSERTS", cpp_layout_asserts()),
        ("RRT_TYPES", geometry_type_mask(specialize_types)),
        ("DIMENSION", len(controls)),
        ("FK_DOF", len(kin.joints)),
        ("CONTROLS", ", ".join(map(str, controls))),
        ("COLLISION_FUNCTIONS", collision_sources(())),
        ("CACHED_COLLISION_FUNCTIONS", collision_sources(trigonometry)),
        ("COLLISION_KERNEL", collision_kernel(kin, spheres)),
    ]

    files = _collision_runtime(kin, "rrt/generated_model.cuh")
    for path in sorted((TEMPLATES / "rrt").iterdir()):
        name = path.relative_to(TEMPLATES).as_posix()
        files[name] = template(name, replacements)
    for name in ("sdf", "broad"):
        output_name = f"collision/{name}.cuh"
        files[output_name] = template(output_name, replacements)
    return files
