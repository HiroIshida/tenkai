# tenkai [![CI](https://github.com/HiroIshida/tenkai/actions/workflows/ci.yml/badge.svg)](https://github.com/HiroIshida/tenkai/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/tenkai.svg)](https://pypi.org/project/tenkai/) (alpha)

tenkai (展開 in Japanese) is a GPU-accelerated batched motion planner supporting RRT-Connect and ERT-Connect.
It generates robot-specific kernels from URDF models and plans paths from Python
on NVIDIA CUDA or AMD HIP GPUs.

It is designed for throughput (many solves at once), not latency
(one solve as fast as possible; for that, use [VAMP](https://github.com/KavrakiLab/vamp)!).

tenkai is heavily inspired by VAMP's
robot-specific code generation and vectorized collision checking, adapted here
for GPUs. It also builds on my earlier projects,
[_tenkai](https://github.com/HiroIshida/_tenkai) (expression compilation) and
[plainmp](https://github.com/HiroIshida/plainmp) (SDFs and collision checking).

See [PORTING.md](PORTING.md) for porting credits (whether ported manually or with AI assistance).

## Setup

```sh
pip install tenkai
```

Requires Linux, Python 3.12+, and either the CUDA Toolkit (`nvcc`) or ROCm (`hipcc`, wave32 GPUs such as RDNA).
See [example/](example/) for usage.

## Check configurations for collisions

Use `build_collision` for collision checks alone. If you already have a
`build_rrt` result, call its `checker` method to reuse the compiled kernels.
Both keep the environments on the GPU for the lifetime of the checker.

```python
from tenkai import build_collision

compiled = build_collision(urdf, spheres, output)
with compiled.checker(environments) as checker:
    flags = checker.collisions(qs, environment_ids)
    matrix = checker.collisions(qs)
```

Each row of `qs` contains all joints in `compiled.model["input_joint_names"]`
order. Supply one environment ID per row to get one flag per configuration.
Omit IDs to check all pairs, with environments on rows and configurations on
columns. A value of 1 indicates a collision. An open planner also provides
`planner.collisions(...)` for queries using its existing environments.

## Find collision-free goal configurations

Run `uv run python example/ik.py` to solve two Panda grasp poses.
Pass the URDF, collision YAML, build directory and target `link` to `build_ik`.
The solver takes root-relative targets in `[x, y, z, qx, qy, qz, qw]` order.

```python
from tenkai import build_ik

compiled = build_ik(urdf, spheres, output, link="panda_grasptarget")
initial = rng.uniform(compiled.lower, compiled.upper, (128, len(compiled.joint_names)))
with compiled.solver(environments) as solver:
    solutions = solver.solve(targets, initial, environment_ids, max_solutions=8)
```

The solver keeps the environments on the GPU across calls to `solve`. Pass one
environment ID per target. Create another solver from the same build to change
the environments.

Supply one set of initial configurations for the batch or one per target with shape
`(targets, seeds, joints)`. The solver checks the final configurations for self and
environment collisions. It returns one array per target in control joint order,
possibly empty. Defaults are 1 mm position error and 0.01 rad orientation error.
After the first valid solution, each pick maximizes the distance to its nearest
previous pick in normalized joint space. Use the planner to check paths to these goals.

## Reuse one path across a batch

Pass a single `experience` array of shape `(waypoints, control_joints)` to
`solve` to use ERT-Connect. Each problem adapts the path to its own start
and goal, then searches for a detour if the adapted path collides.
Omit `experience` for RRT-Connect.

```python
with compiled.planner(environments, problem_count=len(starts), batch_size=256) as planner:
    results = planner.solve(starts, goals, environment_ids, seeds, experience=path)
    paths = planner.paths()
```

Use a previous solution in control joint order. ERT-Connect samples segments
by waypoint index, so include intermediate waypoints for detours. With only
two waypoints it can only check the straight line. Pass `ert=ERTConfig(...)`
to tune the segment fractions (`omega_min`, `omega_max`) and exploration radius (`eps`).

## Benchmark

RRT-Connect successful solves per second of tenkai 0.2.0 vs. single-threaded VAMP 0.6.4;
parentheses show throughput relative to VAMP. See [bench/](bench/) for setup and reproduction.

**Multiple problems**: 1,024 different scenes solved in parallel.

<img width="700" alt="Throughput on diverse scenes" src="https://github.com/user-attachments/assets/59af0388-924b-40ef-a6ca-da7fb7a31961" />

**Single problem**: one scene solved in parallel with different seeds.

<img width="700" alt="Throughput on single problems" src="https://github.com/user-attachments/assets/df2d9e7a-e315-4661-958e-ee29bce6227c" />
