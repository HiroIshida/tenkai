"""Generate standalone and warp-cooperative collision checks for a robot."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import batched

from tenkai.codegen.emitter import Options, node_expression, number, template
from tenkai.codegen.grid import collision_grid_source, enclosure_expressions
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
        "TENKAI_COLLISION_INLINE",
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


def collision_bindings(kin: KinematicModel, geometry: CollisionDag) -> dict[str, str]:
    return {
        **collision_runtime(kin, geometry, "collision.cuh"),
        "collision/bindings.cu": template(
            "collision/bindings.cu", [("LAYOUT_ASSERTS", cpp_layout_asserts(SCENE_STRUCTS))]
        ),
    }


def collision_runtime(
    kin: KinematicModel, geometry: CollisionDag, model_header: str
) -> dict[str, str]:
    return {
        **scene_sources(model_header, index_objects=True),
        "collision/bindings.cuh": template("collision/bindings.cuh", [("FK_DOF", len(kin.joints))]),
        "collision/grid.cuh": collision_grid_source(geometry, len(kin.joints)),
    }


def scene_sources(model_header: str, *, index_objects: bool) -> dict[str, str]:
    return {
        "device_buffer.cuh": template("device_buffer.cuh"),
        "scene.cuh": template(
            "scene.cuh", [("MODEL_HEADER", model_header), ("INDEX_OBJECTS", int(index_objects))]
        ),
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
            generic = "".join(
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
            blocked = (
                self.blocked_self_tests(a, b)
                if len(a) * len(b) >= 32
                else "".join(
                    self.self_tile(rows, columns)
                    for rows in batched(a, 2)
                    for columns in batched(b, 4)
                )
            )
            tests = f"#ifdef TENKAI_GROUPED_COLLISION\n{blocked}#else\n{generic}#endif\n"
            # Recomputing poses inside the leaf keeps them out of the caller.
            self.define(name, [*a, *b], "", tests, set(self.cached_inputs))
        return self.call(name, [], body)

    def blocked_self_tests(self, a: Sequence[int], b: Sequence[int]) -> str:
        def split(ids: Sequence[int]) -> list[Sequence[int]]:
            if len(ids) <= 16:
                return [ids]
            positions = [self.geometry.spheres[i].position for i in ids]
            axis = max(
                range(3), key=lambda k: max(p[k] for p in positions) - min(p[k] for p in positions)
            )
            ordered = sorted(ids, key=lambda i: self.geometry.spheres[i].position[axis])
            middle = (len(ordered) + 1) // 2
            return split(ordered[:middle]) + split(ordered[middle:])

        left, right = split(a), split(b)
        lines = []
        for group in (*left, *right):
            points = ", ".join(self.center(i) for i in group)
            lines.append(
                f"    const auto box_{group[0]} = tenkai_f32::center_bounds({{{points}}});\n"
            )
        for row in left:
            for column in right:
                radii = [
                    self.radius(max(group, key=lambda i: self.geometry.spheres[i].radius))
                    for group in (row, column)
                ]
                lines.append(
                    f"    if (tenkai_f32::near_blocks(box_{row[0]}, box_{column[0]}, "
                    f"{radii[0]}, {radii[1]})) {{\n"
                )
                lines.append(self.self_tile(row, column))
                lines.append("    }\n")
        return "".join(lines)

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

    groups = list(batched(links, 2 if mode == WARP else 1))
    for i, ids in enumerate(groups):
        if mode == WARP:
            body.lines.append("#ifdef TENKAI_GROUPED_COLLISION\n")
            # Defer the base pair so a blocked arm can reject the edge first.
            arm_first = groups[(i + 1) % len(groups)]
            group = {link: links[link] for link in arm_first}
            _link_group(body, group, leaves, options, mode, indexed=True)
            body.lines.append("#else\n")
        for link in ids:
            _link_group(body, {link: links[link]}, leaves, options, mode, indexed=False)
        if mode == WARP:
            body.lines.append("#endif\n")
        # Both traversals rejoin at the same warp vote interval.
        for _ in ids:
            body.vote(mode)


def _link_group(
    body: CollisionBody,
    group: dict[int, list[int]],
    leaves: CollisionLeaves,
    options: Options,
    mode: CollisionMode,
    *,
    indexed: bool,
) -> None:
    with body.block("    {\n"):
        bounds = {}
        for link in group:
            bound = leaves.geometry.bounds.get(link)
            if bound is not None:
                center = body.point(bound.center)
                name = f"enclosing_{link}"
                bounds[link] = name
                body.lines.append(
                    f"    const tenkai_f32::Sphere {name} = "
                    f"{{{center}, {number(bound.sphere.radius)}f}};\n"
                )

        mixed = indexed and bool(bounds)
        if mixed:
            with body.block(
                "    if ((Types & (tenkai_f32::BoxType | tenkai_f32::CylinderType)) "
                "&& scene.broad_objects) {\n"
            ):
                _mixed_objects(body, group, bounds, leaves, options)
            body.lines.append("    else\n")

        with body.block("    {\n") if mixed else nullcontext():
            for primitive, field in _OBSTACLES:
                count = f"environment.{field}.count"
                if mode.typed_counts:
                    count = f"(Types & tenkai_f32::{primitive}Type ? {count} : 0)"
                with body.block(
                    "#ifdef __CUDACC__\n    #pragma unroll 1\n#endif\n"
                    f"    for (size_t i = 0; i != {count}; ++i) {{\n"
                ):
                    body.lines.append(
                        f"    const auto& obstacle = scene.{field}"
                        f"[environment.{field}.offset + i];\n"
                    )
                    _test_links(body, group, bounds, leaves, options, mode, primitive)
        if options.ground:
            with body.block("    {\n"):
                body.lines.append("    const auto& obstacle = scene.grounds[environment_id];\n")
                _test_links(body, group, bounds, leaves, options, mode, "Ground")


_OBSTACLES = (("Box", "boxes"), ("Sphere", "spheres"), ("Cylinder", "cylinders"))


def _mixed_objects(
    body: CollisionBody,
    group: dict[int, list[int]],
    bounds: dict[int, str],
    leaves: CollisionLeaves,
    options: Options,
) -> None:
    proxies = dict(bounds)
    for link, members in group.items():
        if link in bounds:
            continue
        i = members[0]
        nodes = leaves.geometry.centers[i]
        name = f"singleton_{link}"
        body.lines.append(f"    tenkai_f32::Sphere {name};\n")
        # The FP32 leaf can contract the singleton's FK differently from this caller.
        with body.block("    {\n"):
            body.lines.append("    using namespace tenkai_f32;\n")
            body.lines.append(enclosure_expressions(leaves.geometry.dag, nodes))
            arguments = ", ".join(f"v{node}" for node in nodes)
            body.lines.append(f"    {name} = envelope(center({arguments}), {leaves.radius(i)});\n")
        proxies[link] = name

    body.lines.append("    const auto range = scene.broad_ranges[environment_id];\n")
    for link, enclosing in proxies.items():
        body.lines.append(
            f"    const auto probe_{link} = tenkai_f32::padded_probe({enclosing});\n"
            f"    const float high_{link} = tenkai_f32::projected_upper(range, probe_{link});\n"
            f"    const bool in_{link} = !(high_{link} < range.lower);\n"
        )
    body.lines.append(f"    if ({' | '.join(f'in_{link}' for link in group)})\n")
    with body.block(
        "    for (size_t i = 0; i < environment.boxes.count + "
        "environment.spheres.count + environment.cylinders.count; ++i) {\n"
    ):
        body.lines.append(
            "    const auto item = scene.broad_objects[range.offset + i];\n"
            f"    if ({' && '.join(f'high_{link} < item.lower' for link in group)}) break;\n"
        )
        possible = {}
        for link in group:
            possible[link] = f"possible_{link}"
            body.lines.append(
                f"    const bool possible_{link} = in_{link} && "
                f"tenkai_f32::near_object(item, probe_{link});\n"
            )
        with body.block(f"    if ({' | '.join(possible.values())}) {{\n"):
            for primitive, field in _OBSTACLES:
                with body.block(
                    f"    if ((Types & tenkai_f32::{primitive}Type) && "
                    f"item.type == tenkai_f32::{primitive}Type) {{\n"
                ):
                    body.lines.append(f"    const auto& obstacle = scene.{field}[item.index];\n")
                    _test_links(body, group, bounds, leaves, options, WARP, primitive, possible)


def _test_links(
    body: CollisionBody,
    group: dict[int, list[int]],
    bounds: dict[int, str],
    leaves: CollisionLeaves,
    options: Options,
    mode: CollisionMode,
    primitive: str,
    possible: dict[int, str] | None = None,
) -> None:
    gates = {}
    for link, enclosing in bounds.items():
        test = f"tenkai_f32::may_intersect(obstacle, {enclosing})"
        if possible is not None:
            test = f"{possible[link]} && {test}"
        if len(group) == 2 and possible is None:
            body.lines.append(f"    const bool near_{link} = {test};\n")
            test = f"near_{link}"
        gates[link] = test
    if possible is not None:
        gates = possible | gates
    # Let the compiler defer the second exact bound test past the first leaf.
    both = len(bounds) == 2 and possible is None
    with body.block(f"    if ({' | '.join(gates.values())}) {{\n") if both else nullcontext():
        for link, members in group.items():
            opening = f"    if ({gates[link]}) {{\n" if link in gates else "    {\n"
            with body.block(opening):
                for batch in batched(members, options.sphere_batch_size):
                    body.lines.extend((leaves.obstacle(primitive, batch, body), mode.lane_exit))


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
