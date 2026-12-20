"""Generate RRT sources and keep the tenkai.cuda entry points available."""

from collections.abc import Sequence, Set

from tenkai._paths import TEMPLATES as TEMPLATES
from tenkai.codegen.collision import SCALAR as SCALAR
from tenkai.codegen.collision import WARP as WARP
from tenkai.codegen.collision import CollisionBody as CollisionBody
from tenkai.codegen.collision import CollisionLeaves as CollisionLeaves
from tenkai.codegen.collision import CollisionMode as CollisionMode
from tenkai.codegen.collision import collision_bindings as collision_bindings
from tenkai.codegen.collision import collision_definition as collision_definition
from tenkai.codegen.collision import collision_function as collision_function
from tenkai.codegen.collision import collision_kernel as collision_kernel
from tenkai.codegen.collision import collision_runtime
from tenkai.codegen.collision import generate_collision_function as generate_collision_function
from tenkai.codegen.collision import generate_collision_kernel as generate_collision_kernel
from tenkai.codegen.collision import link_collision_body as link_collision_body
from tenkai.codegen.collision import point_expression as point_expression
from tenkai.codegen.collision import scene_sources as scene_sources
from tenkai.codegen.collision import self_collision_body as self_collision_body
from tenkai.codegen.emitter import DagEmitter as DagEmitter
from tenkai.codegen.emitter import Options as Options
from tenkai.codegen.emitter import generate_centers_kernel as generate_centers_kernel
from tenkai.codegen.emitter import generate_fk_kernel as generate_fk_kernel
from tenkai.codegen.emitter import node_expression as node_expression
from tenkai.codegen.emitter import number as number
from tenkai.codegen.emitter import template as template
from tenkai.dag import Trig
from tenkai.ids import JointId, NodeId
from tenkai.layout import cpp_layout_asserts
from tenkai.modeling import KinematicModel, SelfCollisionRules, Sphere, collision_expressions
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

    files = collision_runtime(kin, "rrt/generated_model.cuh")
    for path in sorted((TEMPLATES / "rrt").iterdir()):
        name = path.relative_to(TEMPLATES).as_posix()
        files[name] = template(name, replacements)
    for name in ("sdf", "broad"):
        output_name = f"collision/{name}.cuh"
        files[output_name] = template(output_name, replacements)
    return files
