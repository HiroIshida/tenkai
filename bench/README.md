# Benchmarks

## RRT-Connect throughput

```sh
uv run --locked python bench/compare_rrtc.py --backend cuda  # or hip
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

## Compiler

```sh
uv run --locked python bench/compiler.py --backend cuda  # or hip
```

Measures code generation and native compilation time of `build_rrt()`. A GPU is
not required.
