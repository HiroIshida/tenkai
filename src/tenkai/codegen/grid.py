"""Generate per-pose FK enclosures for the Cartesian collision grid."""

from collections.abc import Sequence

from tenkai.codegen.emitter import node_expression, number, template
from tenkai.dag import Binary, Constant, Dag, Input, InverseSqrt, Sign, Trig, dependencies
from tenkai.ids import NodeId
from tenkai.modeling import CollisionDag


def collision_grid_source(geometry: CollisionDag, dof: int) -> str:
    links: dict[int, list[int]] = {}
    for i, sphere in enumerate(geometry.spheres):
        if sphere.link_index not in geometry.rules.self_only_links:
            links.setdefault(sphere.link_index, []).append(i)

    groups: list[str] = []
    outputs: list[NodeId] = []
    stores: list[str] = []
    radii: list[str] = []
    member = 0
    for group, (link, members) in enumerate(links.items()):
        begin = member
        for i in members:
            nodes = geometry.centers[i]
            outputs.extend(nodes)
            arguments = ", ".join(f"v{node}" for node in nodes)
            radius = number(geometry.spheres[i].radius) + "f"
            radii.append(radius)
            stores.append(f"    pose.members[{member}] = center({arguments});\n")
            member += 1
        bound = geometry.bounds.get(link)
        bound_nodes = bound.center if bound else geometry.centers[members[0]]
        radius = number(bound.sphere.radius if bound else geometry.spheres[members[0]].radius)
        outputs.extend(bound_nodes)
        arguments = ", ".join(f"v{node}" for node in bound_nodes)
        stores.append(f"    pose.bounds[{group}] = center({arguments});\n")
        groups.append(f"{{{begin}, {member}, {radius}f}}")

    return template(
        "collision/grid.cuh",
        [
            ("LINK_COUNT", len(groups)),
            ("SPHERE_COUNT", member),
            ("RADII", ", ".join(radii)),
            ("FK_DOF", dof),
            ("GROUPS", ", ".join(groups)),
            ("CENTERS", enclosure_expressions(geometry.dag, outputs) + "".join(stores)),
        ],
    )


def enclosure_expressions(dag: Dag, outputs: Sequence[NodeId]) -> str:
    expressions = []
    for i, needed in enumerate(dag.required_nodes(outputs)):
        if not needed:
            continue
        node = dag.nodes[i]
        expression = node_expression(dag, NodeId(i), "q")
        if isinstance(node, Trig):
            # URDF joint phases have one multiply before their SFU operation.
            angle = dag.nodes[node.angle]
            same_input = isinstance(angle, (Input, Constant)) or (
                isinstance(angle, Binary)
                and all(isinstance(dag.nodes[n], (Constant, Input)) for n in dependencies(angle))
            )
            error = "0.f" if same_input else "INFINITY"
            expression = f"Estimate(__{node.op.value}f(v{node.angle}.value), {error})"
        elif isinstance(node, InverseSqrt):
            expression = f"Estimate(__frsqrt_rn(v{node.value}.value), INFINITY)"
        elif isinstance(node, Sign):
            expression = f"Estimate(copysignf(1.f, v{node.value}.value), INFINITY)"
        expressions.append(f"    const Estimate v{i} = {expression};\n")
    return "".join(expressions)
