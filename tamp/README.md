# Panda task and motion planning

Run from the repository root with Python 3.12 and uv. Planning needs a GPU with
CUDA or ROCm. All scenes except `single` also need a C++20 compiler
(`CXX`, default `c++`) for the first run. The default scene is the five-cylinder tabletop demo.

```sh
uv run --locked --group tamp python -m tamp
uv run --locked --group tamp python -m tamp random
```

| Scene | Default case | Cylinders | Task in the saved example |
| --- | ---: | ---: | --- |
| `single` | 83 | 5 | Move one blocker and lift the target |
| `multi` | 11 | 9 | Clear eight blockers in two rows |
| `dense` | 173 | 25 | Relocate all 24 blockers |
| `random` | 163 | 30 | Find and move 13 blockers in scattered clutter |
| `drawer` | 54 | 12 | Open the drawer, move four cans, deliver the target, restore the cans and close the drawer |

Use `--case N` to try another layout. The search is bounded and can fail.
A successful run writes `artifacts/tamp/<scene>-<case>.npz`. The printed time
excludes compiling the solver and saving the plan.

## Replay

The [saved plans](examples/) can be rendered without running the planner.
Rendering requires EGL with OpenGL 4.3 and the Franka visual meshes
(`link0.dae` through `link7.dae`, `hand.dae` and `finger.dae`). By default the
renderer looks in `~/.cache/skrobot/franka_description/meshes/visual`.
Pass `--meshes PATH` to use another directory and `--device N` to select an EGL device.

```sh
uv run --locked --group tamp python -m tamp.render tamp/examples/single.npz
uv run --locked --group tamp python -m tamp.render artifacts/tamp/random-163.npz --fixed
```

The MP4s go to `artifacts/tamp/`. Orange cylinders move out of the way of the
teal target. Use `--fixed` for a stationary camera without captions.

The plans use collision spheres and idealized grasps. They are simulation examples.
Run the replay and search tests with `uv run --locked --group tamp python -m pytest tamp`.
