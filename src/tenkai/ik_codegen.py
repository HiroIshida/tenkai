"""Specialize pose IK to a target link and the planner's control joint order."""

from tenkai.compiler import ControlJoint
from tenkai.cuda import DagEmitter, Options, generate_collision_function, number, template
from tenkai.dag import Constant, Dag, Input
from tenkai.ids import JointId, NodeId
from tenkai.layout import SCENE_STRUCTS, cpp_layout_asserts
from tenkai.modeling import KinematicModel
from tenkai.modeling.collision import CollisionConfig
from tenkai.modeling.transform import cross


def ik_sources(
    kin: KinematicModel,
    link: str,
    joints: list[ControlJoint],
    config: CollisionConfig,
    options: Options,
) -> dict[str, str]:
    controls = [JointId(joint["index"]) for joint in joints]
    if not controls or len(set(controls)) != len(controls):
        raise ValueError("IK requires nonempty, distinct control_joint_names")
    if link not in kin.link_names:
        raise ValueError(f"unknown IK target link: {link}")

    dag, outputs = pose_jacobian(kin, link, controls)
    dag, outputs = dag.optimize(outputs, options.optimization)
    emitter = DagEmitter("ik", dag, len(controls), outputs, options)

    def store(index: int, value: NodeId) -> str:
        if index < 7:
            return f"  pose[{index}] = v{value};\n"
        row, col = divmod(index - 7, len(controls))
        return f"  jacobian[{row}][{col}] = v{value};\n"

    spheres = config.resolve(kin)
    rules = config.resolve_rules(kin, spheres)
    replacements: list[tuple[str, str | int]] = [
        ("DIMENSION", len(controls)),
        ("FK_DOF", len(kin.joints)),
        ("CONTROLS", ", ".join(map(str, controls))),
        ("LOWER", ", ".join(number(joint["lower"]) + "f" for joint in joints)),
        ("UPPER", ", ".join(number(joint["upper"]) + "f" for joint in joints)),
        (
            "CONTINUOUS",
            ", ".join(str(kin.joints[i].kind == "continuous").lower() for i in controls),
        ),
        ("POSE_JACOBIAN", emitter.body("q", store)),
    ]
    return {
        "solver.cuh": template("ik/solver.cuh", replacements),
        "kernels.cuh": template("ik/kernels.cuh", replacements),
        "bindings.cu": template(
            "ik/bindings.cu", (("LAYOUT_ASSERTS", cpp_layout_asserts(SCENE_STRUCTS)),)
        ),
        "device_buffer.cuh": template("rrt/device_buffer.cuh"),
        "collision.cuh": generate_collision_function(kin, spheres, options, rules=rules),
    }


def pose_jacobian(
    kin: KinematicModel, link: str, controls: list[JointId]
) -> tuple[Dag, list[NodeId]]:
    """Return xyz, xyzw and the row-major world-frame geometric Jacobian."""
    pose = kin.poses[kin.link_names.index(link)]
    outputs = [*pose.translation, *pose.rotation]
    # Before optimization every joint on the path occurs in the pose expression.
    ancestors = kin.dag.required_nodes(outputs)
    dag = Dag(kin.dag.nodes.copy())
    zero = dag.constant(0)
    zeros = (zero, zero, zero)
    columns = [(*zeros, *zeros)] * len(controls)
    indices = {joint: JointId(i) for i, joint in enumerate(controls)}
    for node, (frame, local_axis) in kin.joint_frames.items():
        joint = dag.nodes[node]
        assert isinstance(joint, Input)
        if joint.index not in indices:
            dag.nodes[node] = Constant(0.0)
            continue
        col = indices[joint.index]
        dag.nodes[node] = Input(col)
        if not ancestors[node]:
            continue
        axis = frame.rotate_vector(dag, local_axis)
        if kin.joints[joint.index].kind == "prismatic":
            columns[col] = (*axis, *zeros)
        else:
            x, y, z = (dag.sub(p, o) for p, o in zip(pose.translation, frame.translation))
            columns[col] = (*cross(dag, axis, (x, y, z)), *axis)

    for row in zip(*columns):
        outputs.extend(row)
    return dag, outputs
