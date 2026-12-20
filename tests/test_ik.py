"""Pose IK, feasibility and diversity in control joint order."""

import ctypes as ct
import math
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from helpers import FakeCompiler, evaluate, execute

from tenkai import IKBuild, KinematicModel, Options, build_ik, sdf
from tenkai.build import Backend
from tenkai.compiler import control_joints
from tenkai.dag import InverseSqrt, Optimization
from tenkai.ids import JointId
from tenkai.ik_codegen import ik_sources, pose_jacobian, step_expressions
from tenkai.modeling import read_config
from tenkai.scheduling import schedule

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"
CHAIN = FIXTURES / "fk_chain.urdf"
CONFIG = FIXTURES / "compiler/chain.yaml"


def fk(kin: KinematicModel, link: str, controls: list[int], q: np.ndarray) -> np.ndarray:
    full = np.zeros(len(kin.joints))
    full[controls] = q
    values = evaluate(kin.dag, full.tolist())
    pose = kin.poses[kin.link_names.index(link)]
    return np.array([values[i] for i in (*pose.translation, *pose.rotation)])


@pytest.mark.parametrize("link", ["tool", "pitch_link", "sensor"])
def test_geometric_jacobian_matches_fk_differences(link: str) -> None:
    kin = KinematicModel.from_urdf(CHAIN.read_text())
    controls = [3, 2, 0]
    q = np.array([0.25, 0.75, -0.5])
    dag, outputs = pose_jacobian(kin, link, [JointId(i) for i in controls])
    values = evaluate(dag, q.tolist())
    data = np.array([values[i] for i in outputs])
    np.testing.assert_allclose(data[:7], fk(kin, link, controls, q))

    jacobian = data[7:].reshape(6, -1)
    for i, delta in enumerate(np.eye(len(q)) * 1e-6):
        plus = fk(kin, link, controls, q + delta)
        minus = fk(kin, link, controls, q - delta)
        dp = (plus - minus) / 2e-6
        v, w = data[3:6], data[6]
        omega = 2 * (w * dp[3:6] - dp[6] * v + np.cross(v, dp[3:6]))
        np.testing.assert_allclose(jacobian[:, i], np.r_[dp[:3], omega], atol=1e-8)


@pytest.mark.parametrize("mode", ["none", "basic", "algebraic"])
@pytest.mark.parametrize(
    "q",
    [
        [0.25, 0.15, -0.3, 0.2],
        pytest.param([0.0] * 6, id="singular-joint-space"),
        pytest.param([0.0] * 7, id="singular-task-space"),
        [0.25, 0.15, -0.3, 0.2, 1.25, -0.2, -0.9, 0.3],
    ],
)
def test_ik_step_matches_damped_least_squares(mode: Optimization, q: list[float]) -> None:
    root = ROOT / "assets/fetch"
    kin = KinematicModel.from_urdf((root / "fetch.urdf").read_text())
    names = read_config((root / "collision.yaml").read_text()).control_joint_names
    controls = [JointId(kin.joint_names.index(name)) for name in names[: len(q)]]
    target = np.array([0.7, -0.1, 0.8, 0.5, -0.5, 0.5, 0.5])

    dag, outputs = pose_jacobian(kin, "gripper_link", controls)
    values = evaluate(dag, q)
    pose = np.array([values[i] for i in outputs[:7]])
    jacobian = np.array([values[i] for i in outputs[7:]]).reshape(6, -1)
    v, u = target[3:6], pose[3:6]
    rotation = pose[6] * v - target[6] * u - np.cross(v, u)
    error = np.r_[target[:3] - pose[:3], math.copysign(2, target[3:] @ pose[3:]) * rotation]
    weighted = jacobian.T @ np.diag([1, 1, 1, 0.0625, 0.0625, 0.0625])
    delta = np.linalg.solve(weighted @ jacobian + 1e-3 * np.eye(len(q)), weighted @ error)

    dag, outputs = step_expressions(kin, "gripper_link", controls)
    assert sum(isinstance(node, InverseSqrt) for node in dag.nodes) == min(6, len(q))
    dag, outputs = dag.optimize(outputs, mode)
    order = schedule(dag, outputs, live_budget=64)
    for sign in (1, -1):
        target[3:] *= sign
        result = execute(dag, order, q, target.tolist())
        np.testing.assert_allclose(result, np.r_[error, delta], atol=1e-5)


@pytest.fixture
def compiled_ik(tmp_path: Path, fake_compiler: FakeCompiler, binding_library: Path) -> IKBuild:
    compiled = build_ik(CHAIN, CONFIG, tmp_path, link="tool", options=Options(ground=False))
    return replace(compiled, library=binding_library)


def test_generated_solver_on_host(tmp_path: Path) -> None:
    kin = KinematicModel.from_urdf(CHAIN.read_text())
    config = read_config(CONFIG.read_text())
    joints = control_joints(kin, config.control_joint_names)
    sources = ik_sources(kin, "tool", joints, config, Options())
    assert all("TPL_" not in source for source in sources.values())
    (tmp_path / "solver.cuh").write_text(sources["solver.cuh"])
    library = tmp_path / "ik-host.so"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++14",
            "-shared",
            "-fPIC",
            "-O2",
            "-I",
            str(tmp_path),
            str(FIXTURES / "ik.cpp"),
            "-o",
            str(library),
        ],
        check=True,
    )
    solve = ct.CDLL(str(library)).solve
    floats = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    solve.argtypes = [floats, floats, ct.c_uint32]
    solve.restype = ct.c_bool
    for yaw, slide in [(1.4, 0.3), (-0.8, -1), (0.1, 1)]:
        target = fk(kin, "tool", [0, 3], np.array([yaw, slide])).astype(np.float32)
        for sign in (1, -1):
            target[3:] *= sign
            q = np.zeros(2, dtype=np.float32)
            assert solve(q, target, 24)
            np.testing.assert_allclose(q, [yaw, slide], atol=1e-5)
    q = np.zeros(2, dtype=np.float32)
    assert not solve(q, target, 1)
    assert not solve(q, np.array([8, 1, 0, 0, 0, 0, 1], dtype=np.float32), 24)
    assert np.all(q <= [joint["upper"] for joint in joints])


def test_ik_solver_owns_and_reuses_one_scene(compiled_ik: IKBuild) -> None:
    native = ct.CDLL(str(compiled_ik.library))
    assert native.live_scenes() == 0
    targets = [[0, 0, 0, 0, 0, 0, 1]] * 2
    seeds = [[0.25, 0.5]]
    with compiled_ik.solver([[], []]) as solver:
        assert native.live_scenes() == 1
        first, second = solver.solve(targets, seeds, [0, 1])
        np.testing.assert_array_equal(first, seeds)
        assert second.shape == (0, 2)
        with compiled_ik.solver([]) as other:
            assert native.live_scenes() == 2
            with pytest.raises(ValueError, match="environment ID"):
                other.solve(targets, seeds, [0, 1])
        assert native.live_scenes() == 1
        first, second = solver.solve(targets, seeds, [1, 0])
        assert first.shape == (0, 2)
        np.testing.assert_array_equal(second, seeds)
    solver.close()
    assert native.live_scenes() == 0
    with pytest.raises(RuntimeError, match="closed"):
        solver.solve(targets, seeds, [0, 1])
    with pytest.raises(RuntimeError, match="closed"):
        solver.__enter__()


def test_ik_scene_validation_and_cleanup(compiled_ik: IKBuild) -> None:
    with pytest.raises(ValueError, match="Ground"):
        compiled_ik.solver([sdf.Ground()])
    with pytest.raises(ValueError, match="user exception"):
        with compiled_ik.solver([]):
            raise ValueError("user exception")
    assert ct.CDLL(str(compiled_ik.library)).live_scenes() == 0


def test_ik_input_validation(compiled_ik: IKBuild) -> None:
    targets = [[0, 0, 0, 0, 0, 0, 1]]
    seeds = [[[0, 0]]]
    with compiled_ik.solver([]) as solver:
        with pytest.raises(ValueError, match="quaternions"):
            solver.solve([[0] * 7], seeds, [0])
        with pytest.raises(ValueError, match="shape"):
            solver.solve(targets, [[0, 0, 0]], [0])
        with pytest.raises(ValueError, match="seed count"):
            solver.solve(targets, np.empty((1, 0, 2)), [0])
        with pytest.raises(ValueError, match="finite"):
            solver.solve(targets, [[[0, math.nan]]], [0])
        with pytest.raises(ValueError, match="joint limits"):
            solver.solve(targets, [[[0, 2]]], [0])
        with pytest.raises(ValueError, match="environment ID"):
            solver.solve(targets, seeds, [1])
        with pytest.raises(ValueError, match="rotation_tolerance"):
            solver.solve(targets, seeds, [0], rotation_tolerance=4)
        with pytest.raises(ValueError, match="iterations"):
            solver.solve(targets, seeds, [0], iterations=0)


@pytest.mark.gpu_compile
def test_compile_ik(tmp_path: Path, gpu_backend: Backend, gpu_arch: str) -> None:
    compiled = build_ik(CHAIN, CONFIG, tmp_path, link="tool", backend=gpu_backend, arch=gpu_arch)
    assert compiled.library.is_file()


@pytest.mark.gpu
def test_ik_filters_and_selects_across_warp_boundaries(
    tmp_path: Path, gpu_backend: Backend, gpu_arch: str
) -> None:
    config = tmp_path / "ik.yaml"
    config.write_text("""
control_joint_names: [slide, yaw, roll]
collision_spheres:
  base: {spheres: [[5, 0, 0, 0.1]]}
  slide_link: {spheres: [[0, 0, 0, 0.1]]}
self_collision_pairs: [[base, slide_link]]
""")
    compiled = build_ik(
        CHAIN,
        config,
        tmp_path,
        link="yaw_link",
        options=Options(ground=False),
        backend=gpu_backend,
        arch=gpu_arch,
    )
    targets = np.tile([1, 0, 0, 0, 0, 0, 1.0], (3, 1))
    targets[2, 0] = 2
    targets[1, 6] = -3
    initial = np.zeros((3, 67, 3))
    initial[:, :, 1] = 0.5
    initial[:, 1, 0] = -1  # self collision
    initial[:, 2, 2] = math.tau
    initial[:, 34, 0] = 1
    initial[:, 66, 0] = 0.5
    obstacle = sdf.Sphere(center=(7, 0, 0), radius=0.1)
    geometry = sdf.MaskedGeometry([obstacle], np.array([[False], [True]]))
    with compiled.solver(geometry) as solver:
        geometry.active[:] = False
        free, blocked, unreachable = solver.solve(targets, initial[0], [0, 1, 0])
        np.testing.assert_allclose(free[:, 0], [0, 1, 0.5])
        np.testing.assert_allclose(blocked[:, 0], [0, 0.5])
        np.testing.assert_allclose(free[:, 1:], 0, atol=1e-6)
        assert unreachable.shape == (0, 3)
        initial[1, :, 0] = -0.5
        separated = solver.solve(targets[:2], initial[:2], [0, 0], min_distance=0.3)
        (again,) = solver.solve(targets[:1], initial[0], [1])
        np.testing.assert_array_equal(again, blocked)
    np.testing.assert_allclose(separated[0][:, 0], [0, 1])
    np.testing.assert_allclose(separated[1][:, 0], [-0.5])


@pytest.mark.gpu
@pytest.mark.parametrize(
    "robot,link,reference",
    [
        ("panda", "panda_grasptarget", [0, -0.4, 0, -2, 0, 1.6, 0.785]),
        ("fetch", "gripper_link", [0.25, 0.15, -0.3, 0.2, 1.25, -0.2, -0.9, 0.3]),
    ],
)
def test_multistart_ik(
    tmp_path: Path,
    gpu_backend: Backend,
    gpu_arch: str,
    robot: str,
    link: str,
    reference: list[float],
) -> None:
    root = ROOT / "assets" / robot
    urdf = root / f"{robot}.urdf"
    compiled = build_ik(
        urdf, root / "collision.yaml", tmp_path, link=link, backend=gpu_backend, arch=gpu_arch
    )
    kin = KinematicModel.from_urdf(urdf.read_text())
    controls = [kin.joint_names.index(name) for name in compiled.joint_names]
    target = fk(kin, link, controls, np.array(reference))
    seeds = np.random.default_rng(0).uniform(
        compiled.lower, compiled.upper, (1, 128, len(controls))
    )
    with compiled.solver([sdf.Ground()]) as solver:
        (solutions,) = solver.solve([target], seeds, [0], max_solutions=4)
    assert solutions.shape == (4, len(controls))
    assert (solutions >= compiled.lower.astype("f")).all()
    assert (solutions <= compiled.upper.astype("f")).all()
    for q in solutions:
        actual = fk(kin, link, controls, q)
        assert np.linalg.norm(actual[:3] - target[:3]) < 1e-3
        assert abs(actual[3:] @ target[3:]) > math.cos(0.01 / 2)
