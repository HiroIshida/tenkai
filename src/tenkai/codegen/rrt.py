"""Specialize collision checks and planner sources to the controlled joints."""

from collections.abc import Sequence, Set

from tenkai._paths import TEMPLATES
from tenkai.codegen.collision import (
    WARP,
    CollisionLeaves,
    collision_function,
    collision_kernel,
    collision_runtime,
)
from tenkai.codegen.emitter import Options, template
from tenkai.dag import Trig
from tenkai.ids import JointId, NodeId
from tenkai.layout import cpp_layout_asserts
from tenkai.modeling import (
    CollisionDag,
    KinematicModel,
    SelfCollisionRules,
    Sphere,
    collision_expressions,
)
from tenkai.sdf import SpecializationType, geometry_type_mask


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
    check_rrt_controls(kin, controls)
    geometry = collision_expressions(kin, spheres, options.optimization, rules)
    return rrt_sources(
        kin, geometry, [JointId(i) for i in controls], options, geometry_type_mask(specialize_types)
    )


def rrt_sources(
    kin: KinematicModel,
    geometry: CollisionDag,
    controls: Sequence[JointId],
    options: Options,
    type_mask: int,
) -> dict[str, str]:
    dependent = geometry.dag.depends_on_inputs(controls)
    moving = [
        index
        for index, center in enumerate(geometry.centers)
        if any(dependent[node] for node in center)
    ]

    def collision_functions(cached_inputs: tuple[NodeId, ...]) -> str:
        leaves = CollisionLeaves(geometry, cached_inputs)
        functions = collision_function(
            "tenkai_collision_one",
            geometry,
            range(len(geometry.spheres)),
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
        ("RRT_TYPES", type_mask),
        ("DIMENSION", len(controls)),
        ("FK_DOF", len(kin.joints)),
        ("CONTROLS", ", ".join(map(str, controls))),
        ("COLLISION_FUNCTIONS", collision_functions(())),
        ("CACHED_COLLISION_FUNCTIONS", collision_functions(trigonometry)),
        ("COLLISION_KERNEL", collision_kernel(kin, geometry.spheres)),
    ]

    files = collision_runtime(kin, geometry, "rrt/generated_model.cuh")
    for path in sorted((TEMPLATES / "rrt").iterdir()):
        name = path.relative_to(TEMPLATES).as_posix()
        files[name] = template(name, replacements)
    for name in ("sdf", "broad"):
        output_name = f"collision/{name}.cuh"
        files[output_name] = template(output_name, replacements)
    return files


def check_rrt_controls(kin: KinematicModel, controls: Sequence[int]) -> None:
    if not controls:
        raise ValueError("RRT requires at least one controlled joint")
    if any(not 0 <= i < len(kin.joints) for i in controls):
        raise ValueError("RRT control index exceeds FK joint count")
    if len(set(controls)) != len(controls):
        raise ValueError("duplicate RRT control index")
