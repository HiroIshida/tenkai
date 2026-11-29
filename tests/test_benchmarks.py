"""Standalone benchmark entry points and compiler timing."""

import ctypes as ct
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import tyro
from helpers import evaluate

from tenkai import sdf
from tenkai.build import Backend
from tenkai.compiler import ModelMetadata, generate
from tenkai.modeling import KinematicModel, center_expressions, read_config

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets/fetch/fetch.urdf"
SPHERES = ROOT / "assets/fetch/collision.yaml"
START = np.array([0, 1.32, 1.4, -0.2, 1.72, 0, 1.66, 0])


@pytest.fixture
def compare(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setitem(sys.modules, "vamp_baseline", None)
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    return importlib.import_module("compare_rrtc")


@pytest.mark.parametrize("script", ["compiler.py", "compare_rrtc.py", "vamp_rrtc.py"])
def test_script_help(script: str, tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "bench" / script), "--help"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--repeats" in result.stdout


@pytest.mark.gpu_compile
def test_standalone_benchmark_report(
    tmp_path: Path,
    gpu_backend: Backend,
    gpu_arch: str,
) -> None:
    destination = tmp_path / "compiler.py"
    shutil.copyfile(ROOT / "bench/compiler.py", destination)
    command = [
        sys.executable,
        str(destination),
        "--urdf",
        str(URDF),
        "--spheres",
        str(SPHERES),
        "--output",
        str(tmp_path / "results"),
        "--repeats",
        "1",
        "--backend",
        gpu_backend,
        "--arch",
        gpu_arch,
    ]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    report = json.loads((tmp_path / "results/results.json").read_text())
    assert report["math"] == "f32-sfu"
    assert report["backend"] == gpu_backend
    compiler_name = "hipcc" if gpu_backend == "hip" else "nvcc"
    sample = report["samples_seconds"][0]
    assert sample["codegen"] > 0
    assert sample[compiler_name] > 0
    assert sample["total"] >= sample["codegen"] + sample[compiler_name]
    assert report["median_seconds"] == sample


def test_throughput_counts_successes_and_excludes_warmup(
    compare: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = iter([2, 1, 0])
    clock = iter([1.0, 1.1, 2.0, 2.2])
    monkeypatch.setattr(compare.time, "perf_counter", lambda: next(clock))
    report = compare.measure(lambda: next(counts), repeats=2).report(batch=2)
    assert report["successes"] == [1, 0]
    assert report["milliseconds"] == pytest.approx([100, 200])
    assert report["success_rate"] == 0.25
    assert report["successes_per_second"] == pytest.approx(5)
    assert report["attempts_per_second"] == pytest.approx(2 / 0.15)


@pytest.mark.parametrize(
    "args",
    [
        ["--multiplier", "0"],
        ["--batch-size", "0"],
        ["--batch-size", str(2**32)],
        ["--shuffle-seed", "-1"],
        ["--repeats", "0"],
    ],
)
def test_invalid_benchmark_settings(compare: ModuleType, args: list[str]) -> None:
    with pytest.raises(SystemExit) as failure:
        tyro.cli(compare.main, args=args)
    assert failure.value.code == 2


def test_shuffle_preserves_problem_inputs_and_seeds(compare: ModuleType) -> None:
    ids = np.tile(np.arange(16, dtype=np.uint32), 8)
    starts = ids[:, None].astype(np.float64)
    batch = compare.Batch(starts, starts + 100, ids, ids.astype(np.uint64) + 42)
    shuffled = batch.shuffled(42)
    assert not np.array_equal(shuffled.ids, ids)
    np.testing.assert_array_equal(np.sort(shuffled.ids), np.sort(ids))
    np.testing.assert_array_equal(shuffled.starts[:, 0], shuffled.ids)
    np.testing.assert_array_equal(shuffled.goals[:, 0], shuffled.ids + 100)
    np.testing.assert_array_equal(shuffled.seeds, shuffled.ids + 42)
    np.testing.assert_array_equal(shuffled.ids, batch.shuffled(42).ids)
    np.testing.assert_array_equal(batch.ids, ids)


@pytest.fixture(scope="module")
def vamp_adapter(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[ModuleType, ct.CDLL, ModelMetadata]:
    pytest.importorskip("vamp", reason="install the bench extra for VAMP tests")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "bench"))
        module = importlib.import_module("vamp_baseline")
        directory = tmp_path_factory.mktemp("vamp")
        model = generate(URDF, SPHERES, directory / "model").model
        library = module.build_vamp(URDF, SPHERES, directory / "adapter")
    return module, library, model


def test_vamp_uses_ground_height(vamp_adapter: tuple[ModuleType, ct.CDLL, ModelMetadata]) -> None:
    module, library, model = vamp_adapter
    problems = importlib.import_module("problems")
    cases = problems.ProblemSet(
        START, np.array([START, START]), [[sdf.Ground()], [sdf.Ground(0.6)]], 1
    )
    with module.planner(library, model, cases) as planner:
        assert planner.valid(0, START)
        assert not planner.valid(1, START)


@pytest.mark.parametrize(
    "obstacle",
    [
        sdf.Sphere((0.8, 0.2, 0.8), 0.2),
        sdf.Box((0.8, 0.2, 0.8), (0.4, 0.2, 0.6), ((0.6, 0, 0.8), (0, 1, 0), (-0.8, 0, 0.6))),
        sdf.Cylinder((0.8, 0.2, 0.8), 0.2, 0.4, ((0.6, 0, 0.8), (0, 1, 0), (-0.8, 0, 0.6))),
    ],
)
def test_vamp_detects_obstacles(
    vamp_adapter: tuple[ModuleType, ct.CDLL, ModelMetadata], obstacle: sdf.CollisionObject
) -> None:
    module, library, model = vamp_adapter
    problems = importlib.import_module("problems")
    lower = np.array([j["lower"] for j in model["control_joints"]])
    upper = np.array([j["upper"] for j in model["control_joints"]])
    configurations = np.random.default_rng(24).uniform(lower, upper, (512, len(lower)))
    environments = [[sdf.Ground()], [sdf.Ground(), obstacle]]
    cases = problems.ProblemSet(START, np.array([START, START]), environments, 1)
    with module.planner(library, model, cases) as planner:
        free = [planner.valid(0, q) for q in configurations]
        blocked = [planner.valid(1, q) for q in configurations]
    assert all(b <= f for f, b in zip(free, blocked, strict=True))
    assert sum(blocked) < sum(free)


def test_vamp_replays_seeded_solves(
    vamp_adapter: tuple[ModuleType, ct.CDLL, ModelMetadata],
) -> None:
    module, library, model = vamp_adapter
    problems = importlib.import_module("problems")
    goals = np.array([START, START + [0.1, 0, 0, 0, 0, 0, 0, 0]])
    cases = problems.ProblemSet(START, goals, [[sdf.Ground()], [sdf.Ground()]], 2)
    with module.planner(library, model, cases) as planner:
        solve = planner.batch_solve(cases.batch())
        assert solve() == solve() == 4
        for index, goal in enumerate(goals):
            length = planner.solve(index, 42 + index)
            path = planner.path(length)
            np.testing.assert_allclose(path[[0, -1]], [START, goal], atol=1e-6)
            assert all(planner.valid(index, q) for q in path)
            assert planner.solve(index, 42 + index) == length
            np.testing.assert_array_equal(planner.path(length), path)


def test_vamp_closed_finger_spheres_match_fetch(
    vamp_adapter: tuple[ModuleType, ct.CDLL, ModelMetadata],
) -> None:
    module, library, model = vamp_adapter
    problems = importlib.import_module("problems")
    kin = KinematicModel.from_urdf(URDF.read_text())
    spheres = read_config(SPHERES.read_text()).resolve(kin)
    links = json.loads((ROOT / "tests/fixtures/fetch_vamp.json").read_text())["sphere_links"]
    indices = [
        i
        for link in dict.fromkeys(links)
        for i, s in enumerate(spheres)
        if kin.link_names[s.link_index] == link
    ]
    dag, outputs = center_expressions(kin, spheres, "none")
    start = START + [0.1, 0, 0, 0, 0, 0, 0, 0]
    cases = problems.ProblemSet(start, np.array([start]), [[sdf.Ground()]], 1)
    with module.planner(library, model, cases) as planner:
        for q in (start, start + [0, 0, 0, 4, 0, -4, 0, 5]):
            joints = [0.0] * len(kin.joints)
            for joint, value in zip(model["control_joints"], q, strict=True):
                joints[joint["index"]] = float(value)
            values = evaluate(dag, joints)
            centers = np.array([values[node] for node in outputs]).reshape(-1, 3)
            actual = planner.spheres(q)
            np.testing.assert_allclose(actual[:, :3], centers[indices], atol=1e-5, rtol=0)
            np.testing.assert_allclose(
                actual[:, 3], [spheres[i].radius for i in indices], atol=1e-8, rtol=0
            )


def test_vamp_rejects_different_robot(
    vamp_adapter: tuple[ModuleType, ct.CDLL, ModelMetadata], tmp_path: Path
) -> None:
    module, _, _ = vamp_adapter
    with pytest.raises(ValueError, match="bundled Fetch"):
        module.build_vamp(ROOT / "tests/fixtures/arm.urdf", SPHERES, tmp_path)
