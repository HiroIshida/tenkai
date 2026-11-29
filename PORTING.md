# Porting provenance

## Core library

| Upstream repository | Item | License | Files in tenkai | Porting method | AI model |
| --- | --- | --- | --- | --- | --- |
| [ompl/ompl](https://github.com/ompl/ompl) | Shortcut algorithm | [BSD-3-Clause](https://github.com/ompl/ompl/blob/1.6.0/LICENSE) | [shortcut.cuh](src/tenkai/templates/rrt/shortcut.cuh), [shortcut.py](src/tenkai/shortcut.py) | Understand the [random shortcut algorithm](https://github.com/ompl/ompl/blob/1.6.0/src/ompl/geometric/src/PathSimplifier.cpp#L187) → reimplement in CUDA/HIP; carry over parameter meanings and default behavior. | GPT-6 astra |
| [KavrakiLab/vamp](https://github.com/KavrakiLab/vamp) | RRT-Connect tree balancing | [Apache-2.0](https://github.com/KavrakiLab/vamp/blob/v0.6.4/LICENSE.txt) | [rrtc.cuh](src/tenkai/templates/rrt/rrtc.cuh) | Understand the [tree balancing rule](https://github.com/KavrakiLab/vamp/blob/v0.6.4/src/impl/vamp/planning/rrtc.hh#L99-L108) → reimplement as an integer comparison in the warp search; carry over the default `tree_ratio = 1` and `start_tree_first`. | Claude Sonnet 5.5 |

## Assets

| Upstream repository | Item | License | Files in tenkai | Porting method | AI model |
| --- | --- | --- | --- | --- | --- |
| [fetchrobotics/fetch_ros](https://github.com/fetchrobotics/fetch_ros) | Fetch model | [CC BY-NC-SA 4.0](https://github.com/fetchrobotics/fetch_ros/blob/d22b98f6c21577895f4d2e3a8bd54e329083732b/fetch_description/package.xml) | [fetch.urdf](assets/fetch/fetch.urdf) | Keep the kinematics and joint limits of [`fetch.urdf`](https://github.com/fetchrobotics/fetch_ros/blob/d22b98f6c21577895f4d2e3a8bd54e329083732b/fetch_description/robots/fetch.urdf); drop geometry, inertial, and simulator data. | — |
| [KavrakiLab/vamp](https://github.com/KavrakiLab/vamp) | Fetch collision spheres | [Apache-2.0](https://github.com/KavrakiLab/vamp/blob/681813351b745f7b5732761a026b06a97c494a95/LICENSE.txt) | [collision.yaml](assets/fetch/collision.yaml) | Extract spheres from [`fetch_spherized.urdf`](https://github.com/KavrakiLab/vamp/blob/681813351b745f7b5732761a026b06a97c494a95/resources/fetch/fetch_spherized.urdf) and self-collision pairs from `Fetch::fkcc_debug`. | — |
| [KavrakiLab/vamp](https://github.com/KavrakiLab/vamp) | Panda model | [Apache-2.0](https://github.com/KavrakiLab/vamp/blob/v0.6.4/LICENSE.txt) | [panda.urdf](assets/panda/panda.urdf), [collision.yaml](assets/panda/collision.yaml) | Extract kinematics and collision spheres from [`panda_spherized.urdf`](https://github.com/KavrakiLab/vamp/blob/v0.6.4/resources/panda/panda_spherized.urdf) and self-collision pairs from `Panda::fkcc_debug`. | GPT-6 |
| [HiroIshida/plainmp](https://github.com/HiroIshida/plainmp) | Single benchmark problems | [BSD-3-Clause](https://github.com/HiroIshida/plainmp/blob/master/LICENSE-BSD3) | [single_problems](bench/single_problems) | Transcribe start, goal, and obstacles of [`panda_plan.py`](https://github.com/HiroIshida/plainmp/blob/master/example/bench/panda_plan.py) and [`fetch_plan.py`](https://github.com/HiroIshida/plainmp/blob/master/example/bench/fetch_plan.py); replace Panda's ground box with a ground plane at its top face. | Claude Sonnet 5.5 |
