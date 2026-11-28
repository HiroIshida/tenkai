# Benchmarks

`compare_rrtc.py` measures tenkai GPU RRT-Connect throughput.
The default workload is **1,048,576 solves**: 1,024 different Fetch problems,
each repeated 1,024 times, then shuffled with seed 42. Repetitions reuse the
same shuffled order and per-problem seeds.

```sh
uv run --locked python bench/compare_rrtc.py --backend hip
```

Use `--backend cuda` for NVIDIA GPUs. The defaults are 8,192 concurrent GPU
searches, one warmup batch, and three timed batches. A quick smoke run is:

```sh
uv run --locked python bench/compare_rrtc.py --backend hip --multiplier 1 --repeats 1
```

`--multiplier` controls copies of each problem, `--shuffle-seed` controls their
order, and `--batch-size` limits concurrent GPU searches. The GPU receives the
whole workload in one call; each completed worker immediately takes the next
problem. This avoids repeatedly waiting for the last few searches in small
batches. Inputs are shuffled once before warmup and reused for every repetition;
shuffling, compilation, and initialization are excluded from timing.

GPU compilation uses `tenkai.build_rrt()` and the selected CUDA or HIP toolkit.
The benchmark runs with the standard project dependencies; no bench extra is
needed.

## Results

Results are written to `artifacts/rrtc-bench/results.json`; change the directory
with `--output`. The report includes raw timings and success counts for every
repeat, median batch time, attempts/s, **successful solves/s**, and success rate.
Failed plans remain in the workload and count as attempts, not successes. The
report also records the problem checksum, shuffle seed, input-order checksum,
worker count, and planning settings.

Times cover the synchronous Python API. tenkai reuses GPU buffers and
includes input, result metadata, and packed path transfers to the CPU. Explicit
`path()`/`paths()` calls are excluded. Every copy uses seed
`42 + case index`, rather than an independent new seed.

Planning uses step size 1.0, motion resolution 0.02, and
`max_nodes = max_rounds = 8192`, with uniform sampling and L-infinity edge
interpolation. Shortcutting is off.

The Fetch model uses VAMP's 111 collision spheres: 97 participate in environment
checks, with 48 self-collision link pairs (2,586 sphere pairs). Base spheres
participate only in self-collision because they overlap the floor.
`--urdf` and `--spheres` can override the registered model; the problem data
must be compatible with that model.

## Problem set

The 1,024 Fetch cases share a start but have different goals and environments.
There are 128 cases for each obstacle count from 1 to 8, mixing boxes, spheres,
and cylinders with different sizes and poses, plus one ground plane per scene.
The YAML is a release asset, downloaded with `gh` and checksum-verified on first
use into `artifacts/rrtc-problems/fetch_problems.yaml`:
<https://github.com/HiroIshida/tenkai/releases/download/bench-fetch-data-v1/fetch_problems.yaml>

To download it manually:

```sh
mkdir -p artifacts/rrtc-problems
curl -L -o artifacts/rrtc-problems/fetch_problems.yaml \
  https://github.com/HiroIshida/tenkai/releases/download/bench-fetch-data-v1/fetch_problems.yaml
sha256sum artifacts/rrtc-problems/fetch_problems.yaml
```

`--problems PATH` selects another YAML. Its fields are `start`, `multiplier`, and
`problems`; each problem contains `goal` and `obstacles`. Joint vectors follow
`collision.yaml`'s `control_joint_names`; obstacles use `tenkai.sdf` class names
and fields. This benchmark's `--multiplier` overrides the YAML multiplier.
Registered sets are defined in `problems.py`; changed datasets use new release
tags and checksums rather than overwriting published assets.

The published Fetch cases were kept only if plainmp and tenkai solved them and
both paths passed endpoint, joint-bound, self-collision, and environment checks
along every edge at 0.005 resolution on HIP.

## Compiler benchmark

```sh
uv run --locked python bench/compiler.py --backend hip --repeats 3
```

`compiler.py` measures code generation, native compilation, and total
`build_rrt()` time. Every repetition rebuilds, retaining the first sample.
Python imports and GPU driver JIT are excluded; a GPU is not required.
Outputs default to `artifacts/compiler-bench/`. Both scripts accept `--arch`
(default `compute_75` for CUDA or `gfx1201` for HIP).

## Historical self-collision comparison

The historical self collision comparison compiled variants with and without the
link broad phase, leaving external collision identical. It compared 32,768 random
configurations in empty and box/ground environments, then RRT batches of 512,
2,048 and 8,192. Each allocation received three warmup calls; nine measured pairs
alternated the variant order. Reports include all samples, medians and quartiles.
Collision flags, search results and first-trial path hashes matched between
variants; every planning problem succeeded. Times include Python API overhead,
transfers and per-call collision scratch allocation. They exclude compilation,
planner allocation, warmups and validation.

On 2026-11-15, the previous Fetch configuration (69 spheres, 14 self-collision
link pairs, without lower-body primitives) gave these median RRT times
(nine measured pairs, milliseconds per batch):

| GPU | Batch | Direct narrow | Broad → narrow | Time reduction |
| --- | ---: | ---: | ---: | ---: |
| NVIDIA RTX A500 Laptop | 512 | 156.719 | 63.591 | 59.4% |
| NVIDIA RTX A500 Laptop | 2,048 | 559.159 | 192.731 | 65.5% |
| NVIDIA RTX A500 Laptop | 8,192 | 2,277.111 | 769.708 | 66.2% |
| AMD Radeon RX 9070 XT | 512 | 58.047 | 35.135 | 39.5% |
| AMD Radeon RX 9070 XT | 2,048 | 64.132 | 38.108 | 40.6% |
| AMD Radeon RX 9070 XT | 8,192 | 153.090 | 83.718 | 45.3% |

For the 32,768-configuration collision API batch, direct/broad times were
0.905/0.880 ms (empty scene) and 1.912/1.664 ms (box/ground) on NVIDIA;
0.509/0.440 ms and 0.527/0.485 ms on AMD. These short API timings include
allocation and transfers, so they do not isolate kernel execution time.
All flags, search results and paths matched between variants on each backend;
cross-backend paths differ. Broad phase is now always enabled based on the RRT
results. This comparison covers one robot and planning problem.

Raw samples and generated CUDA sources are under
`bench/artifacts/self-collision-20261115/cuda/`; the AMD report is under the
adjacent `hip/` directory. The compiler, assets and comparison script from before
the option was removed are preserved in `source.tar.gz` in the same artifact
directory. To reproduce the comparison, extract that archive and run its
`bench/self_collision.py` with `PYTHONPATH=src`, adding `--backend hip` on AMD.
