"""Specialize pose IK to a target link and the planner's control joint order."""

from tenkai.compiler import ControlJoint
from tenkai.cuda import DagEmitter, Options, generate_collision_function, number, template
from tenkai.dag import Constant, Dag, Input, InverseSqrt, Sign, Target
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

    n = len(controls)
    dag, outputs = step_expressions(kin, link, controls)
    dag, outputs = dag.optimize(outputs, options.optimization)

    def emit(name: str, values: list[NodeId]) -> str:
        emitter = DagEmitter("ik", dag, n, values, options)
        return emitter.body("q", lambda i, value: f"  {name}[{i}] = v{value};\n")

    spheres = config.resolve(kin)
    rules = config.resolve_rules(kin, spheres)
    replacements: list[tuple[str, str | int]] = [
        ("DIMENSION", n),
        ("FK_DOF", len(kin.joints)),
        ("CONTROLS", ", ".join(map(str, controls))),
        ("LOWER", ", ".join(number(joint["lower"]) + "f" for joint in joints)),
        ("UPPER", ", ".join(number(joint["upper"]) + "f" for joint in joints)),
        (
            "CONTINUOUS",
            ", ".join(str(kin.joints[i].kind == "continuous").lower() for i in controls),
        ),
        ("RESIDUAL", emit("e", outputs[:6])),
        ("DELTA", emit("dq", outputs[6:])),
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


def step_expressions(
    kin: KinematicModel, link: str, controls: list[JointId]
) -> tuple[Dag, list[NodeId]]:
    """Return the six pose errors and the unclipped joint update."""
    dag, outputs = pose_jacobian(kin, link, controls)
    error = _residual(dag, outputs[:7])
    n = len(controls)
    jacobian = [outputs[i : i + n] for i in range(7, len(outputs), n)]
    return dag, [*error, *_damped_step(dag, jacobian, error)]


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


def _residual(dag: Dag, pose: list[NodeId]) -> list[NodeId]:
    target = [dag.push(Target(i)) for i in range(7)]
    error = [dag.sub(target[i], pose[i]) for i in range(3)]

    # target * conjugate(pose) expresses the rotation in the Jacobian's frame.
    dot = dag.mul(target[3], pose[3])
    for i in range(4, 7):
        dot = dag.add(dot, dag.mul(target[i], pose[i]))
    scale = dag.mul(dag.constant(2), dag.push(Sign(dot)))
    for i, j, k in ((3, 4, 5), (4, 5, 3), (5, 3, 4)):
        v = dag.sub(dag.mul(target[i], pose[6]), dag.mul(target[6], pose[i]))
        v = dag.sub(v, dag.mul(target[j], pose[k]))
        error.append(dag.mul(scale, dag.add(v, dag.mul(target[k], pose[j]))))
    return error


def _damped_step(dag: Dag, jacobian: list[list[NodeId]], error: list[NodeId]) -> list[NodeId]:
    """Solve (Jᵀ W J + λI) dq = Jᵀ W e using the lower triangle."""
    n = len(jacobian[0])
    zero = dag.constant(0)
    h = [[zero] * (i + 1) for i in range(n)]
    rhs = [zero] * n
    for r, row in enumerate(jacobian):
        # A quarter-meter lever arm balances rotation and position errors.
        weight = dag.constant(1 if r < 3 else 0.0625)
        for i, entry in enumerate(row):
            a = dag.mul(weight, entry)
            rhs[i] = dag.add(rhs[i], dag.mul(a, error[r]))
            for j in range(i + 1):
                h[i][j] = dag.add(h[i][j], dag.mul(a, row[j]))
    damping = dag.constant(1e-3)
    for i in range(n):
        h[i][i] = dag.add(h[i][i], damping)

    # Store reciprocal diagonals so both triangular solves can reuse them.
    for i in range(n):
        for j in range(i + 1):
            a = h[i][j]
            for k in range(j):
                a = dag.sub(a, dag.mul(h[i][k], h[j][k]))
            h[i][j] = dag.push(InverseSqrt(a)) if i == j else dag.mul(a, h[j][j])
        for j in range(i):
            rhs[i] = dag.sub(rhs[i], dag.mul(h[i][j], rhs[j]))
        rhs[i] = dag.mul(rhs[i], h[i][i])

    for i in reversed(range(n)):
        for j in range(i + 1, n):
            rhs[i] = dag.sub(rhs[i], dag.mul(h[j][i], rhs[j]))
        rhs[i] = dag.mul(rhs[i], h[i][i])
    return rhs
