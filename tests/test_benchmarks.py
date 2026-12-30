"""Standalone benchmark entry points and compiler timing."""

import ctypes as ct
import importlib
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import numpy.typing as npt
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
ROBOT_STARTS = {"fetch": START, "panda": np.array([0.0, -0.6, 0.0, -2.0, 0.0, 1.5, 0.8])}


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
        ["--solves", "0"],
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


@pytest.mark.parametrize(("problem_count", "copies"), [(1, 16_384), (1024, 1024)])
def test_default_copies_per_problem(
    monkeypatch: pytest.MonkeyPatch, problem_count: int, copies: int
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    problems = importlib.import_module("problems")
    cases = problems.ProblemSet(START, np.tile(START, (problem_count, 1)), [[]] * problem_count, 1)
    assert cases.repeated(None).multiplier == copies


@dataclass
class VampAdapter:
    module: ModuleType
    library: ct.CDLL
    model: ModelMetadata
    urdf: Path
    spheres: Path
    start: npt.NDArray[np.float64]


@pytest.fixture(scope="module")
def vamp_adapter(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> VampAdapter:
    pytest.importorskip("vamp", reason="install the bench extra for VAMP tests")
    robot = getattr(request, "param", "fetch")
    urdf = ROOT / f"assets/{robot}/{robot}.urdf"
    spheres = ROOT / f"assets/{robot}/collision.yaml"
    directory = tmp_path_factory.mktemp(f"vamp-{robot}")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "bench"))
        module = importlib.import_module("vamp_baseline")
        model = generate(urdf, spheres, directory / "model").model
        library = module.build_vamp(urdf, spheres, directory / "adapter")
    return VampAdapter(module, library, model, urdf, spheres, ROBOT_STARTS[robot])


def test_vamp_uses_ground_height(vamp_adapter: VampAdapter) -> None:
    problems = importlib.import_module("problems")
    cases = problems.ProblemSet(
        START, np.array([START, START]), [[sdf.Ground()], [sdf.Ground(0.6)]], 1
    )
    with vamp_adapter.module.planner(vamp_adapter.library, vamp_adapter.model, cases) as planner:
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
def test_vamp_detects_obstacles(vamp_adapter: VampAdapter, obstacle: sdf.CollisionObject) -> None:
    problems = importlib.import_module("problems")
    configurations = random_configurations(vamp_adapter.model, 512, 24)
    environments = [[sdf.Ground()], [sdf.Ground(), obstacle]]
    cases = problems.ProblemSet(START, np.array([START, START]), environments, 1)
    with vamp_adapter.module.planner(vamp_adapter.library, vamp_adapter.model, cases) as planner:
        free = [planner.valid(0, q) for q in configurations]
        blocked = [planner.valid(1, q) for q in configurations]
    assert all(b <= f for f, b in zip(free, blocked, strict=True))
    assert sum(blocked) < sum(free)


@pytest.mark.parametrize("vamp_adapter", ["fetch", "panda"], indirect=True)
def test_vamp_replays_seeded_solves(vamp_adapter: VampAdapter) -> None:
    problems = importlib.import_module("problems")
    start = vamp_adapter.start
    goals = np.array([start, start])
    goals[1, 0] += 0.1
    cases = problems.ProblemSet(start, goals, [[sdf.Ground()], [sdf.Ground()]], 2)
    with vamp_adapter.module.planner(vamp_adapter.library, vamp_adapter.model, cases) as planner:
        solve = planner.batch_solve(cases.batch())
        assert solve() == solve() == 4
        for index, goal in enumerate(goals):
            length = planner.solve(index, 42 + index)
            path = planner.path(length)
            np.testing.assert_allclose(path[[0, -1]], [start, goal], atol=1e-6)
            assert all(planner.valid(index, q) for q in path)
            assert planner.solve(index, 42 + index) == length
            np.testing.assert_array_equal(planner.path(length), path)

            sentinel = np.full(path.size + 1, np.nan, dtype=np.float32)
            vamp_adapter.library.vamp_path(planner.handle, sentinel)
            assert np.isnan(sentinel[-1])


@pytest.mark.parametrize(
    ("vamp_adapter", "problem"),
    [("fetch", "fetch_table"), ("panda", "panda_dual_bars")],
    indirect=["vamp_adapter"],
)
def test_prepared_halton_offsets_match_sequential_skip(
    vamp_adapter: VampAdapter, problem: str
) -> None:
    problems = importlib.import_module("problems")
    cases = problems.load_problems(problems.PROBLEM_SETS[problem].path, vamp_adapter.model, 5)
    batch = cases.batch()
    # VAMP rotates Halton bases after one million samples.
    batch.seeds[:] = [1_000_001, 0, 42, 1_000_000, 42]
    with vamp_adapter.module.planner(vamp_adapter.library, vamp_adapter.model, cases) as planner:
        expected = {
            seed: planner.path(planner.solve(0, seed)) for seed in np.unique(batch.seeds).tolist()
        }
        assert all(len(path) > 2 for path in expected.values())
        solve = planner.batch_solve(batch)
        assert solve() == solve() == len(batch)
        for seed, path in expected.items():
            np.testing.assert_array_equal(planner.path(planner.solve(0, seed)), path)


@pytest.mark.parametrize("vamp_adapter", ["fetch", "panda"], indirect=True)
def test_vamp_collision_model_matches_tenkai(vamp_adapter: VampAdapter) -> None:
    problems = importlib.import_module("problems")
    kin = KinematicModel.from_urdf(vamp_adapter.urdf.read_text())
    config = read_config(vamp_adapter.spheres.read_text())
    spheres = config.resolve(kin)
    rules = config.resolve_rules(kin, spheres)
    links = np.array([s.link_index for s in spheres])
    radii = np.array([s.radius for s in spheres])
    # VAMP orders spheres by collision group.
    order = np.concatenate(
        [np.flatnonzero(links == kin.link_names.index(g)) for g in config.groups]
    )
    pairs = np.array(
        [
            (i, j)
            for a, b in rules.self_pairs
            for i in np.flatnonzero(links == a)
            for j in np.flatnonzero(links == b)
        ]
    )
    external = ~np.isin(links, rules.self_only_links)
    dag, outputs = center_expressions(kin, spheres, "none")

    start = vamp_adapter.start
    cases = problems.ProblemSet(start, np.array([start]), [[sdf.Ground()]], 1)
    valid = []
    with vamp_adapter.module.planner(vamp_adapter.library, vamp_adapter.model, cases) as planner:
        for q in random_configurations(vamp_adapter.model, 128, 42):
            joints = [0.0] * len(kin.joints)
            for joint, value in zip(vamp_adapter.model["control_joints"], q, strict=True):
                joints[joint["index"]] = float(value)
            values = evaluate(dag, joints)
            centers = np.array([values[node] for node in outputs]).reshape(-1, 3)
            # VAMP uses approximate SIMD trigonometry and FP32 intermediates.
            np.testing.assert_allclose(
                planner.spheres(q), np.column_stack([centers, radii])[order], atol=1e-5, rtol=0
            )

            gaps = np.linalg.norm(centers[pairs[:, 0]] - centers[pairs[:, 1]], axis=1)
            self_hit = np.any(gaps <= radii[pairs[:, 0]] + radii[pairs[:, 1]])
            ground_hit = np.any(centers[external, 2] <= radii[external])
            valid.append(planner.valid(0, q))
            assert valid[-1] == (not self_hit and not ground_hit)
    assert any(valid) and not all(valid)


def test_vamp_rejects_different_robot(vamp_adapter: VampAdapter, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="bundled Fetch"):
        vamp_adapter.module.build_vamp(ROOT / "tests/fixtures/arm.urdf", SPHERES, tmp_path)


def random_configurations(model: ModelMetadata, count: int, seed: int) -> npt.NDArray[np.float64]:
    lower = np.array([joint["lower"] for joint in model["control_joints"]])
    upper = np.array([joint["upper"] for joint in model["control_joints"]])
    return np.random.default_rng(seed).uniform(lower, upper, (count, len(lower)))
