"""Generate standalone and warp-cooperative collision checks for a robot."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import batched

from tenkai.codegen.emitter import Options, node_expression, number, template
from tenkai.dag import Constant, Input, dependencies
from tenkai.ids import NodeId
from tenkai.layout import SCENE_STRUCTS, cpp_layout_asserts
from tenkai.modeling import (
    CollisionDag,
    KinematicModel,
    SelfCollisionRules,
    Sphere,
    collision_expressions,
)
from tenkai.scheduling import Evaluate, schedule


def generate_collision_kernel(
    kin: KinematicModel,
    spheres: Sequence[Sphere],
    options: Options = Options(),
    *,
    rules: SelfCollisionRules = SelfCollisionRules(),
) -> str:
    geometry = collision_expressions(kin, spheres, options.optimization, rules)
    kernel, _ = collision_sources(kin, geometry, options)
    return kernel


def generate_collision_function(
    kin: KinematicModel,
    spheres: Sequence[Sphere],
    options: Options = Options(),
    *,
    rules: SelfCollisionRules = SelfCollisionRules(),
) -> str:
    geometry = collision_expressions(kin, spheres, options.optimization, rules)
    return _standalone_function(geometry, options)


def collision_sources(
    kin: KinematicModel, geometry: CollisionDag, options: Options
) -> tuple[str, str]:
    """Return the complete batch kernel and the standalone function it embeds."""
    function = _standalone_function(geometry, options)
    return function + collision_kernel(kin, geometry.spheres), function


def _standalone_function(geometry: CollisionDag, options: Options) -> str:
    leaves = CollisionLeaves(geometry)
    function = collision_function(
        "tenkai_collision_one",
        geometry,
        range(len(geometry.spheres)),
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


def collision_bindings(kin: KinematicModel) -> dict[str, str]:
    return {
        **collision_runtime(kin, "collision.cuh"),
        "collision/bindings.cu": template(
            "collision/bindings.cu", [("LAYOUT_ASSERTS", cpp_layout_asserts(SCENE_STRUCTS))]
        ),
    }


def collision_runtime(kin: KinematicModel, model_header: str) -> dict[str, str]:
    return {
        **scene_sources(model_header),
        "collision/bindings.cuh": template("collision/bindings.cuh", [("FK_DOF", len(kin.joints))]),
    }


def scene_sources(model_header: str) -> dict[str, str]:
    return {
        "device_buffer.cuh": template("device_buffer.cuh"),
        "scene.cuh": template("scene.cuh", [("MODEL_HEADER", model_header)]),
    }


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
        self._vote_sites = 0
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

    def vote(self, mode: CollisionMode) -> None:
        # The caller votes on accumulated hits, so we can skip alternate early votes.
        self._vote_sites += 1
        if self._vote_sites % 2 == 0:
            self.lines.append(mode.vote)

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
            # Eight pairs give the scheduler independent distances between early exits.
            tests = "".join(
                self.self_tile(rows, columns) for rows in batched(a, 2) for columns in batched(b, 4)
            )
            # Recomputing poses inside the leaf keeps them out of the caller.
            self.define(name, [*a, *b], "", tests, set(self.cached_inputs))
        return self.call(name, [], body)

    def self_tile(self, rows: Sequence[int], columns: Sequence[int]) -> str:
        # Key on the two radii so their sum is still rounded in device FP32.
        by_radii: dict[tuple[str, str], list[str]] = {}
        for j in columns:
            for i in rows:
                radius_a, radius_b = sorted((self.radius(i), self.radius(j)))
                distance = f"tenkai_f32::squared_distance({self.center(j)}, {self.center(i)})"
                by_radii.setdefault((radius_a, radius_b), []).append(distance)

        tests = []
        for (radius_a, radius_b), distances in by_radii.items():
            while len(distances) > 1:
                distances = [
                    f"fminf({pair[0]}, {pair[1]})" if len(pair) == 2 else pair[0]
                    for pair in batched(distances, 2)
                ]
            limit = f"tenkai_f32::squared_sum_of_radii({radius_a}, {radius_b})"
            tests.append(f"    collision |= {distances[0]} <= {limit};\n")
        return "".join(tests) + "    if (collision) return true;\n"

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

    for group in batched(links, 2 if mode == WARP else 1):
        with body.block("    {\n"):
            broad_tests: list[str] = []
            gates: dict[int, str] = {}
            for link in group:
                bound = geometry.bounds.get(link)
                if bound is None:
                    continue
                enclosing = "enclosing" if len(group) == 1 else f"enclosing_{link}"
                body.lines.append(
                    f"    const tenkai_f32::Sphere {enclosing} = {{{body.point(bound.center)}, "
                    f"{number(bound.sphere.radius)}f}};\n"
                )
                test = f"tenkai_f32::may_intersect(obstacle, {enclosing})"
                if len(group) == 2:
                    broad_tests.append(f"    const bool near_{link} = {test};\n")
                    test = f"near_{link}"
                gates[link] = f"    if ({test}) {{\n"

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
                    body.lines.extend(broad_tests)
                    # Separate branches let the compiler defer the second test past the first leaf.
                    pair_guard = (
                        body.block(f"    if (near_{group[0]} | near_{group[1]}) {{\n")
                        if len(broad_tests) == 2
                        else nullcontext()
                    )
                    with pair_guard:
                        for link in group:
                            with body.block(gates.get(link, "    {\n")):
                                for batch in batched(links[link], options.sphere_batch_size):
                                    body.lines.append(leaves.obstacle(primitive, batch, body))
                                    body.lines.append(mode.lane_exit)
            # All obstacle traversals rejoin before voting with the caller's mask.
            for _ in group:
                body.vote(mode)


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
        body.vote(mode)
