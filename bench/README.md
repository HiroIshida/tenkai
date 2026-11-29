# Benchmarks

## RRT-Connect throughput

```sh
uv run --locked python bench/compare_rrtc.py --backend cuda  # or hip
```

Select the CUDA target explicitly to enable GPU-specific tuning:

```sh
uv run --locked python bench/compare_rrtc.py --arch compute_89  # RTX 4090
uv run --locked python bench/compare_rrtc.py --arch compute_120 --batch-size 16384  # RTX 5090
```

Solves 1,024 Fetch problems, each repeated 1,024 times in shuffled order, and
reports successful solves per second. The whole workload is queued in one call;
finished GPU workers take the next problem. Times are wall time of the Python
API, including transfers, and exclude compilation. Results are written to
`artifacts/rrtc-bench/results.json`; see `--help` for options.

The problem set is downloaded from a
[GitHub release](https://github.com/HiroIshida/tenkai/releases/tag/bench-fetch-data-v1)
on first use. Each scene has one to eight boxes, spheres, and cylinders on a
ground plane.

## Panda many-sphere problems

```sh
uv run --locked python bench/compare_rrtc.py --problem-set panda_spheres
uv run --locked --extra bench python bench/vamp_rrtc.py --problem-set panda_spheres
```

1,024 Panda problems, each with one to eight spheres that block the straight
start–goal motion. The set is downloaded from a
[GitHub release](https://github.com/HiroIshida/tenkai/releases/tag/bench-panda-spheres-data-v1)
on first use; its generator is in [#9](https://github.com/HiroIshida/tenkai/issues/9).

## Single problems

```sh
uv run --locked python bench/compare_rrtc.py --problem-set panda_dual_bars
uv run --locked --extra bench python bench/vamp_rrtc.py --problem-set panda_dual_bars --solves 16384
```

Solves one problem many times, each copy with its own seed. The problems are
ported from [plainmp](https://github.com/HiroIshida/plainmp/tree/master/example/bench)
and kept in [single_problems](single_problems):

- `panda_dual_bars`: Panda swings around two vertical bars.
- `panda_ceiled_dual_bars`: the same with a ceiling at 1 m.
- `fetch_table`: Fetch moves its arm from above to below a table.

## VAMP

```sh
uv run --locked --extra bench python bench/vamp_rrtc.py
```

Runs single-threaded [VAMP](https://github.com/KavrakiLab/vamp) 0.6.4
RRT-Connect on the same problems, order, and seeds. VAMP's Fetch and Panda models
are patched to match tenkai's collision semantics. The adapter is built on first
use and needs a C++17 compiler, Eigen 3.4, and network access.
Results are written to `artifacts/vamp-bench/results.json`.

## Compiler

```sh
uv run --locked python bench/compiler.py --backend cuda  # or hip
```

Measures code generation and native compilation time of `build_rrt()`. A GPU is
not required.
