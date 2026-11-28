"""Standalone benchmark entry points and compiler timing."""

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

from tenkai.build import Backend

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets/fetch/fetch.urdf"
SPHERES = ROOT / "assets/fetch/collision.yaml"


@pytest.fixture
def compare(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setitem(sys.modules, "vamp_baseline", None)
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    return importlib.import_module("compare_rrtc")


@pytest.mark.parametrize("script", ["compiler.py", "compare_rrtc.py"])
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
