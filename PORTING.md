# Porting provenance

| Item | Upstream repository | License | Files in tenkai | Porting method | AI model |
| --- | --- | --- | --- | --- | --- |
| Shortcut algorithm | [ompl/ompl](https://github.com/ompl/ompl) | [BSD-3-Clause](https://github.com/ompl/ompl/blob/1.6.0/LICENSE) | [shortcut.cuh](src/tenkai/templates/rrt/shortcut.cuh), [shortcut.py](src/tenkai/shortcut.py) | Understand the [random shortcut algorithm](https://github.com/ompl/ompl/blob/1.6.0/src/ompl/geometric/src/PathSimplifier.cpp#L187) → reimplement in CUDA/HIP; carry over parameter meanings and default behavior. | GPT-6 astra |
| RRT-Connect tree balancing | [KavrakiLab/vamp](https://github.com/KavrakiLab/vamp) | [Apache-2.0](https://github.com/KavrakiLab/vamp/blob/v0.6.4/LICENSE.txt) | [rrtc.cuh](src/tenkai/templates/rrt/rrtc.cuh) | Understand the [tree balancing rule](https://github.com/KavrakiLab/vamp/blob/v0.6.4/src/impl/vamp/planning/rrtc.hh#L99-L108) → reimplement as an integer comparison in the warp search; carry over the default `tree_ratio = 1` and `start_tree_first`. | Claude Sonnet 5.5 |
