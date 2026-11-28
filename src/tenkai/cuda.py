"""CUDA emission using the packaged device and runtime templates."""

from collections.abc import Callable, Iterator, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from tenkai.dag import Binary, BinaryOp, Constant, Dag, Input, Optimization, Trig, dependencies
from tenkai.ids import JointId, NodeId
from tenkai.layout import cpp_layout_asserts
from tenkai.modeling import (
    CollisionDag,
    KinematicModel,
    SelfCollisionRules,
    Sphere,
    center_expressions,
    collision_expressions,
)
from tenkai.scheduling import Evaluate, Store, schedule
from tenkai.sdf import SpecializationType, geometry_type_mask

TEMPLATES = Path(__file__).with_name("templates")


@dataclass(frozen=True)
class Options:
    """Code generation settings.

    sphere_batch_size is the maximum number of robot spheres on one link
    sharing an obstacle traversal. It must be a positive integer and is fixed
    at compile time (default: 8).
    ground fixes whether every environment contains one Ground or none.
    """

    optimization: Optimization = "algebraic"
    live_budget: int | None = None
    sphere_batch_size: int = 8
    ground: bool = True

    def __post_init__(self) -> None:
        if self.optimization not in ("none", "basic", "algebraic"):
            raise ValueError("invalid optimization")
        if self.live_budget is not None and self.live_budget < 0:
            raise ValueError("live budget must be nonnegative")
        if self.sphere_batch_size <= 0:
            raise ValueError("sphere batch size must be a positive integer")


def number(value: float) -> str:
    mantissa, exponent = format(value, ".17e").split("e")
    return mantissa + "e" + str(int(exponent))


def template(name: str, replacements: Sequence[tuple[str, str | int]] = ()) -> str:
    source = (TEMPLATES / name).read_text()
    for key, value in replacements:
        # clang-format splits @KEY@ tokens; identifiers and block comments stay intact.
        marker = "TPL_" + key
        source = source.replace("/* " + marker + " */", str(value))
        source = source.replace(marker, str(value))

    return source


def node_expression(dag: Dag, index: NodeId, input_name: str) -> str:
    node = dag.nodes[index]
    match node:
        case Constant(value):
            return number(value) + "f"
        case Input(joint):
            return f"{input_name}[{joint}]"
        case Trig(op, angle):
            return f"__{op.value}f(v{angle})"
        case Binary(op, a, b):
            operator = {BinaryOp.ADD: "+", BinaryOp.SUB: "-", BinaryOp.MUL: "*"}[op]
            return f"v{a} {operator} v{b}"
    assert_never(node)


class DagEmitter:
    def __init__(
        self,
        name: str,
        dag: Dag,
        dof: int,
        outputs: Sequence[NodeId],
        options: Options,
    ) -> None:
        self.name = name
        self.dag = dag
        self.dof = dof
        self.options = options
        self.schedule = schedule(dag, outputs, options.live_budget)

    def source(self) -> str:
        count = self.schedule.output_count

        def store(index: int, value: NodeId) -> str:
            return f"    output[batch * {count} + {index}] = v{value};\n"

        body = self.body(f"(configurations + batch * {self.dof})", store)
        return template(
            "kinematics_batch_kernel.cuh",
            (("NAME", self.name), ("BODY", body)),
        )

    def expression(self, index: NodeId, input_name: str) -> str:
        return node_expression(self.dag, index, input_name)

    def body(
        self,
        input_name: str,
        store: Callable[[int, NodeId], str],
        cached: set[NodeId] | None = None,
    ) -> str:
        source: list[str] = []

        for step in self.schedule.steps:
            if isinstance(step, Store):
                source.append(store(step.index, step.node))
                continue
            if cached is not None and step.node in cached:
                continue

            expression = self.expression(step.node, input_name)
            source.append(f"    const float v{step.node} = {expression};\n")

        return "".join(source)


def generate_fk_kernel(kin: KinematicModel, link_index: int, options: Options = Options()) -> str:
    if not 0 <= link_index < len(kin.poses):
        raise ValueError("link index is out of range")

    pose = kin.poses[link_index]
    dag, outputs = kin.dag.optimize([*pose.translation, *pose.rotation], options.optimization)
    emitter = DagEmitter("tenkai_fk", dag, len(kin.joints), outputs, options)
    return emitter.source()


def generate_centers_kernel(
    kin: KinematicModel, spheres: Sequence[Sphere], options: Options = Options()
) -> str:
    dag, outputs = center_expressions(kin, spheres, options.optimization)
    emitter = DagEmitter("tenkai_centers", dag, len(kin.joints), outputs, options)
    return emitter.source()


@dataclass(frozen=True)
class CollisionMode:
    """Source text that differs between scalar and warp-cooperative collision functions."""

    template_header: str
    mask_parameter: str
    lane_exit: str  # A lane returns as soon as it collides.
    vote: str  # Warp-wide return; every lane of the mask must have rejoined first.
    type_argument: str
    typed_counts: bool


SCALAR = CollisionMode(
    template_header="",
    mask_parameter="",
    lane_exit="    if (collision) return true;\n",
    vote="",
    type_argument="",
    typed_counts=False,
)
WARP = CollisionMode(
    template_header="template <bool Cooperative = false, unsigned Types = tenkai_f32::AllTypes>\n",
    mask_parameter=", unsigned mask = 0xffffffffu",
    lane_exit="    if (!Cooperative && collision) return true;\n",
    vote="    if (Cooperative && __any_sync(mask, collision)) return true;\n",
    type_argument="<Types>",
    typed_counts=True,
)

# Relative cost of one sphere test, used only to choose between inlining and
# calling a leaf.
TEST_COSTS = {"Box": 45, "Sphere": 14, "Cylinder": 44, "Ground": 2}
SELF_TEST_COST = 14
# An inlined leaf's temporaries add to its caller's register demand, so larger
# leaves are called instead.
INLINE_COST_LIMIT = 100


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
    """Sphere tests as device functions of the link poses they read.

    Sphere centers are computed inside the leaf, so they never occupy registers
    in the caller. Leaves are shared by every collision function of a source.
    """

    def __init__(self, geometry: CollisionDag) -> None:
        self.geometry = geometry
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
            cost = TEST_COSTS[kind] * len(spheres)
            self.define(name, spheres, parameter, tests, cost, self.poses(spheres))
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
                + "    }\n"
                for i in a
            )
            cost = SELF_TEST_COST * len(a) * len(b)
            # Self pairs reuse link poses across many tests; taking joints
            # lets the caller drop each pose once its bound is known.
            self.define(name, [*a, *b], "", tests, cost, set())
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
        test_cost: int,
        poses: set[NodeId],
    ) -> None:
        """Define a leaf of the given pose values and joint inputs."""
        dag = self.geometry.dag

        inputs: list[NodeId] = []
        lines: list[str] = []
        visited: set[NodeId] = set()
        cost = test_cost

        def emit(index: NodeId) -> None:
            nonlocal cost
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
            cost += not isinstance(node, Constant)

        for sphere in spheres:
            for node in self.geometry.centers[sphere]:
                emit(node)

        parameters = [parameter] if parameter else []
        parameters.extend(f"float v{node}" for node in inputs)
        qualifier = "__noinline__" if cost > INLINE_COST_LIMIT else "__forceinline__"
        self.parameters[name] = inputs
        self.definitions.append(
            f"\n__device__ {qualifier} bool {name}({', '.join(parameters)}) {{\n"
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


def sphere_batch_collision(
    body: CollisionBody,
    leaves: CollisionLeaves,
    spheres: Sequence[int],
    *,
    ground: bool,
    specialize_types: bool = False,
    bound: str | None = None,
) -> None:
    for primitive, field in (("Box", "boxes"), ("Sphere", "spheres"), ("Cylinder", "cylinders")):
        # Arguments are defined before the loop instead of once per obstacle.
        call = leaves.obstacle(primitive, spheres, body)
        count = f"environment.{field}.count"
        if specialize_types:
            count = f"(Types & tenkai_f32::{primitive}Type ? {count} : 0)"
        body.lines.append(
            "#ifdef __CUDACC__\n"
            "    #pragma unroll 1\n"
            "#endif\n"
            f"    for (size_t i = 0; i < {count}; ++i) {{\n"
            f"        const tenkai_f32::{primitive}& obstacle = "
            f"scene.{field}[environment.{field}.offset + i];\n"
        )
        # One nearby obstacle passes the scene-wide bound test; skip the far ones.
        if bound is not None:
            body.lines.append(
                f"        if (!tenkai_f32::may_intersect(obstacle, {bound})) continue;\n"
            )
        body.lines.extend((call, "    }\n"))

    if ground:
        call = leaves.obstacle("Ground", spheres, body)
        body.lines.append(
            "    {\n"
            "        const tenkai_f32::Ground& obstacle = scene.grounds[environment_id];\n"
            f"{call}    }}\n"
        )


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
        batches = [
            indices[start : start + options.sphere_batch_size]
            for start in range(0, len(indices), options.sphere_batch_size)
        ]
        bound = geometry.bounds.get(link)
        with body.block("    {\n"):
            if bound is None:
                for batch in batches:
                    sphere_batch_collision(
                        body,
                        leaves,
                        batch,
                        ground=options.ground,
                        specialize_types=mode.typed_counts,
                    )
                    body.lines.extend((mode.lane_exit, mode.vote))
                continue

            body.lines.append(
                f"    const tenkai_f32::Sphere enclosing = {{{body.point(bound.center)}, "
                f"{number(bound.sphere.radius)}f}};\n"
            )
            scene_test = (
                f"    if (tenkai_f32::may_intersect{mode.type_argument}"
                "(scene, environment_id, enclosing)) {\n"
            )
            with body.block(scene_test):
                for batch in batches:
                    sphere_batch_collision(
                        body,
                        leaves,
                        batch,
                        ground=options.ground,
                        specialize_types=mode.typed_counts,
                        bound="enclosing",
                    )
                    body.lines.append(mode.lane_exit)
            # Skipped lanes must rejoin before a vote using the caller's mask.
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
    leaves = CollisionLeaves(geometry)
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
    functions = "".join(leaves.definitions) + functions

    replacements: list[tuple[str, str | int]] = [
        ("HAS_GROUND", str(options.ground).lower()),
        ("LAYOUT_ASSERTS", cpp_layout_asserts()),
        ("RRT_TYPES", geometry_type_mask(specialize_types)),
        ("DIMENSION", len(controls)),
        ("FK_DOF", len(kin.joints)),
        ("CONTROLS", ", ".join(map(str, controls))),
        ("COLLISION_FUNCTIONS", functions),
        ("COLLISION_KERNEL", collision_kernel(kin, spheres)),
    ]

    files: dict[str, str] = {}
    for path in sorted((TEMPLATES / "rrt").iterdir()):
        name = path.relative_to(TEMPLATES).as_posix()
        files[name] = template(name, replacements)
    for name in ("sdf", "broad"):
        output_name = f"collision/{name}.cuh"
        files[output_name] = template(output_name, replacements)
    return files
