#!/usr/bin/env python3
"""Measure single-threaded VAMP RRT-Connect throughput on the tenkai benchmark problems."""

import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import tyro
from compare_rrtc import measure
from problems import CONFIG, PROBLEM_SETS, RESOLUTION, download_problems, load_problems, sha256
from vamp_baseline import build_vamp, planner

from tenkai.compiler import generate


def main(
    problem_set: str = "fetch",
    problems: Path | None = None,
    multiplier: int = 128,
    shuffle_seed: int = 42,
    repeats: int = 3,
    output: Path = Path("artifacts/vamp-bench"),
) -> None:
    """Measure VAMP throughput with the problems, order, and seeds of compare_rrtc.py.

    Args:
        problem_set: Registered problem set (fetch or panda_spheres); downloaded with gh.
        problems: Use this YAML instead of the registered set's download.
        multiplier: Copies of each problem; copies replay the same seeds.
        shuffle_seed: Shuffle all copies once; repetitions replay the same order and seeds.
        repeats: Timed batches, following one warmup batch.
    """
    if problem_set not in PROBLEM_SETS:
        print(f"problem-set must be one of {sorted(PROBLEM_SETS)}", file=sys.stderr)
        raise SystemExit(2)
    if repeats < 1 or multiplier < 1 or shuffle_seed < 0:
        print(
            "repeats and multiplier must be positive; shuffle-seed must be nonnegative",
            file=sys.stderr,
        )
        raise SystemExit(2)

    spec = PROBLEM_SETS[problem_set]
    problems = problems or download_problems(spec)
    model = generate(spec.urdf, spec.spheres, output / "model").model
    library = build_vamp(spec.urdf, spec.spheres, output / "adapter")
    cases = load_problems(problems, model, multiplier)
    inputs = cases.batch().shuffled(shuffle_seed)
    batch = len(inputs)
    print(f"{len(cases.goals)} different problems x {multiplier} = {batch:,} solves", flush=True)

    print("Measuring VAMP...", flush=True)
    with planner(library, model, cases) as vamp:
        timing = measure(vamp.batch_solve(inputs), repeats).report(batch)
    report = {
        "batch": batch,
        "problem_count": len(cases.goals),
        "problem_set": problem_set,
        "problems": str(problems.resolve()),
        "problems_sha256": sha256(problems),
        "multiplier": multiplier,
        "shuffle_seed": shuffle_seed,
        "repeats": repeats,
        "warmups": 1,
        "vamp_version": version("vamp-planner"),
        "threads": 1,
        "config": asdict(CONFIG),
        "resolution": {"metric": "L2", "maximum_step": RESOLUTION},
        "vamp": timing,
        "timing": "Python API wall time per batch; builds/setup excluded. "
        "Includes Halton sampler reset/skip and native planner creation per solve.",
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"VAMP: {timing['median_ms']:.3f} ms/batch, "
        f"{timing['successes_per_second']:,.1f} successful solves/s, "
        f"{timing['success_rate']:.3%} success"
    )


if __name__ == "__main__":
    tyro.cli(main, config=(tyro.conf.DisallowNone,))
