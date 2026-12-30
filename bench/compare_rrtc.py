#!/usr/bin/env python3
"""Measure queued tenkai RRT-Connect throughput on shuffled problems."""

import hashlib
import json
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

import tyro
from problems import (
    CONFIG,
    PROBLEM_SETS,
    RESOLUTION,
    Batch,
    download_problems,
    load_problems,
    sha256,
)

from tenkai import RRTBuild, build_rrt, sdf
from tenkai.build import Backend, target_arch


def main(
    problem_set: str = "fetch",
    problems: Path | None = None,
    urdf: Path | None = None,
    spheres: Path | None = None,
    solves: int | None = None,
    batch_size: int = 8192,
    shuffle_seed: int = 42,
    repeats: int = 3,
    backend: Backend = "cuda",
    arch: str | None = None,
    output: Path = Path("artifacts/rrtc-bench"),
) -> None:
    """Measure tenkai GPU throughput on shuffled problems.

    Args:
        problem_set: Registered problem set (see problems.PROBLEM_SETS); releases are downloaded with gh.
        problems: Use this YAML instead of the registered set's download.
        urdf: Robot model; defaults to the registered set's.
        spheres: Collision spheres; defaults to the registered set's.
        solves: Solves per batch (default 16,384 for a single problem, 1,048,576 for a set).
        batch_size: Maximum concurrent GPU searches; completed workers take the next problem.
        shuffle_seed: Shuffle all copies once; repetitions replay the same order and seeds.
        repeats: Timed batches, following one warmup batch.
    """
    if problem_set not in PROBLEM_SETS:
        print(f"problem-set must be one of {sorted(PROBLEM_SETS)}", file=sys.stderr)
        raise SystemExit(2)
    if (
        repeats < 1
        or (solves is not None and not 0 < solves < 2**32)
        or not 0 < batch_size < 2**32
        or shuffle_seed < 0
    ):
        print(
            "repeats must be positive; solves and batch-size must fit positive uint32; "
            "shuffle-seed must be nonnegative",
            file=sys.stderr,
        )
        raise SystemExit(2)

    spec = PROBLEM_SETS[problem_set]
    urdf = urdf or spec.urdf
    spheres = spheres or spec.spheres
    problems = problems or download_problems(spec)
    arch = target_arch(backend, arch)

    compiled = build_rrt(urdf, spheres, output / "build", backend=backend, arch=arch)
    cases = load_problems(problems, compiled.model, 1).repeated(solves)
    inputs = cases.batch().shuffled(shuffle_seed)
    batch = len(inputs)
    print(
        f"{len(cases.goals)} different problems x {cases.multiplier} = {batch:,} solves/batch; "
        f"shuffle seed {shuffle_seed}, {min(batch_size, batch):,} GPU workers",
        flush=True,
    )

    print("Measuring tenkai...", flush=True)
    timing = measure_gpu(compiled, cases.environments, inputs, batch_size, repeats).report(batch)
    report = {
        "batch": batch,
        "problem_count": len(cases.goals),
        "problem_set": problem_set,
        "multiplier": cases.multiplier,
        "shuffle_seed": shuffle_seed,
        "input_order_sha256": hashlib.sha256(inputs.ids.tobytes()).hexdigest(),
        "gpu_batch_size": min(batch_size, batch),
        "gpu_batches": 1,
        "repeats": repeats,
        "warmups": 1,
        "problems": str(problems.resolve()),
        "problems_sha256": sha256(problems),
        "math": compiled.model["math"],
        "external_sphere_count": compiled.model["external_sphere_count"],
        "self_collision_pair_count": compiled.model["self_collision_pair_count"],
        "backend": backend,
        "arch": arch,
        "config": asdict(CONFIG),
        "resolution": RESOLUTION,
        "resolution_norm": "l2",
        "tenkai": timing,
        "timing": "Python API wall time per batch; builds/setup excluded. "
        "GPU reuses buffers and includes input, result and packed path transfers. "
        "Explicit path retrieval is excluded. Repetitions replay the same shuffled inputs.",
        "sampling": "Each copy uses seed 42 + case index, with uniform sampling "
        "and L2 edge interpolation.",
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"tenkai: {timing['median_ms']:.3f} ms/batch, "
        f"{timing['successes_per_second']:,.1f} successful solves/s, "
        f"{timing['success_rate']:.3%} success"
    )


class TimingReport(TypedDict):
    milliseconds: list[float]
    successes: list[int]
    median_ms: float
    attempts_per_second: float
    successes_per_second: float
    success_rate: float


@dataclass
class Measurement:
    milliseconds: list[float]
    successes: list[int]

    def report(self, batch: int) -> TimingReport:
        return {
            "milliseconds": self.milliseconds,
            "successes": self.successes,
            "median_ms": statistics.median(self.milliseconds),
            "attempts_per_second": batch * 1000 / statistics.median(self.milliseconds),
            "successes_per_second": statistics.median(
                count * 1000 / ms
                for count, ms in zip(self.successes, self.milliseconds, strict=True)
            ),
            "success_rate": statistics.mean(self.successes) / batch,
        }


def measure_gpu(
    compiled: RRTBuild,
    environments: list[list[sdf.CollisionObject]],
    inputs: Batch,
    batch_size: int,
    repeats: int,
) -> Measurement:
    with compiled.planner(
        environments,
        config=CONFIG,
        problem_count=len(inputs),
        batch_size=batch_size,
        resolution=RESOLUTION,
    ) as planner:

        def solve_gpu() -> int:
            results = planner.solve(inputs.starts, inputs.goals, inputs.ids, inputs.seeds)
            return sum(result["status"] == "success" for result in results)

        return measure(solve_gpu, repeats)


def measure(solve: Callable[[], int], repeats: int) -> Measurement:
    successes = solve()
    print(f"  warmup: {successes:,} successes", flush=True)
    measurement = Measurement([], [])
    for repeat in range(repeats):
        begin = time.perf_counter()
        successes = solve()
        elapsed = (time.perf_counter() - begin) * 1000
        measurement.milliseconds.append(elapsed)
        measurement.successes.append(successes)
        print(f"  {repeat + 1}/{repeats}: {elapsed:.3f} ms, {successes:,} successes", flush=True)
    return measurement


if __name__ == "__main__":
    tyro.cli(main, config=(tyro.conf.DisallowNone,))
