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

## VAMP

```sh
uv run --locked --extra bench python bench/vamp_rrtc.py
```

Runs single-threaded [VAMP](https://github.com/KavrakiLab/vamp) 0.6.4
RRT-Connect on the same problems, order, and seeds. VAMP's Fetch model is patched
to match tenkai's: closed fingers, no base environment checks, the same joint
bounds and motion resolution, and exact ground and cylinder checks. The adapter
is built on first use and needs a C++17 compiler, Eigen 3.4, and network access.
Results are written to `artifacts/vamp-bench/results.json`.

## Compiler

```sh
uv run --locked python bench/compiler.py --backend cuda  # or hip
```

Measures code generation and native compilation time of `build_rrt()`. A GPU is
not required.
