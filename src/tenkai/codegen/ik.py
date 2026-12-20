"""Specialize pose IK to a target link and the planner's control joint order."""

from tenkai.codegen.collision import generate_collision_function, scene_sources
from tenkai.codegen.emitter import DagEmitter, Options, number, template
from tenkai.dag import Constant, Dag, Input, InverseSqrt, Sign, Target
from tenkai.ids import JointId, NodeId
from tenkai.layout import SCENE_STRUCTS, cpp_layout_asserts
from tenkai.modeling import KinematicModel
from tenkai.modeling.collision import CollisionConfig
from tenkai.modeling.resolved import ControlJoint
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
        **scene_sources("kernels.cuh"),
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
    """Solve (Jᵀ W J + λI) dq = Jᵀ W e in the smaller of joint and task space."""
    # A quarter-meter lever arm balances rotation and position errors.
    weights = (1.0,) * 3 + (0.25**2,) * 3
    damping = 1e-3
    n = len(jacobian[0])
    if n > len(error):
        # Substituting dq = Jᵀ y gives (J Jᵀ + λ W⁻¹) y = e.
        columns = [list(col) for col in zip(*jacobian)]
        h = _gram(dag, columns, columns, [damping / w for w in weights])
        y = _cholesky_solve(dag, h, error.copy())
        return _transpose_mul(dag, jacobian, y)

    weighted: list[list[NodeId]] = []
    for row, w in zip(jacobian, weights, strict=True):
        weight = dag.constant(w)
        weighted.append([dag.mul(weight, entry) for entry in row])
    h = _gram(dag, weighted, jacobian, [damping] * n)
    return _cholesky_solve(dag, h, _transpose_mul(dag, weighted, error))


def _gram(
    dag: Dag, left: list[list[NodeId]], right: list[list[NodeId]], diagonal: list[float]
) -> list[list[NodeId]]:
    """Build the lower triangle of leftᵀ right + diag(diagonal)."""
    zero = dag.constant(0)
    h = [[zero] * (i + 1) for i in range(len(diagonal))]
    for a, b in zip(left, right, strict=True):
        for i, entry in enumerate(a):
            for j in range(i + 1):
                h[i][j] = dag.add(h[i][j], dag.mul(entry, b[j]))
    for i, value in enumerate(diagonal):
        h[i][i] = dag.add(h[i][i], dag.constant(value))
    return h


def _transpose_mul(dag: Dag, matrix: list[list[NodeId]], vector: list[NodeId]) -> list[NodeId]:
    result: list[NodeId] = []
    for col in zip(*matrix):
        total = dag.constant(0)
        for a, b in zip(col, vector, strict=True):
            total = dag.add(total, dag.mul(a, b))
        result.append(total)
    return result


def _cholesky_solve(dag: Dag, h: list[list[NodeId]], rhs: list[NodeId]) -> list[NodeId]:
    n = len(rhs)
    # Store reciprocal diagonals so both triangular solves can reuse them.
    for i in range(n):
        h[i][i] = dag.push(InverseSqrt(h[i][i]))
        rhs[i] = dag.mul(rhs[i], h[i][i])
        for j in range(i + 1, n):
            h[j][i] = dag.mul(h[j][i], h[i][i])
            rhs[j] = dag.sub(rhs[j], dag.mul(h[j][i], rhs[i]))
            for k in range(i + 1, j + 1):
                h[j][k] = dag.sub(h[j][k], dag.mul(h[j][i], h[k][i]))

    for i in reversed(range(n)):
        for j in range(i + 1, n):
            rhs[i] = dag.sub(rhs[i], dag.mul(h[j][i], rhs[j]))
        rhs[i] = dag.mul(rhs[i], h[i][i])
    return rhs
