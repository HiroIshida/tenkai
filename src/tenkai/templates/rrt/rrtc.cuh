#ifndef tenkai_f32_RRT_RRTC_INCLUDED
#define tenkai_f32_RRT_RRTC_INCLUDED
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "common.cuh"
#include "generated_model.cuh"
#include "path_batch.cuh"
#include "types.hpp"

namespace tenkai_f32 {
#ifdef __HIPCC__
constexpr int shortcut_min_blocks = 6;
#else
constexpr int shortcut_min_blocks = 3;
#endif

__host__ __device__ constexpr int rrtc_min_blocks(unsigned types) {
#ifdef __HIPCC__
  return 9;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  // Tighter launch bounds spill live sphere coordinates during edge checks.
  return types == SphereType ? 6 : 8;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
  return 4;
#else
  return 3;
#endif
}

// Every interpolation point is required; reverse edges include their new
// source.
template <unsigned Types = AllTypes>
__device__ __forceinline__ void rrtc_check_edge(RrtCandidate& candidate,
                                                const Scalar* nodes,
                                                const RrtProblem& problem,
                                                const RrtSpace& space,
                                                Scene scene,
                                                bool reverse) {
  const uint32_t lane = threadIdx.x % 32;
  const uint64_t checks =
      uint64_t(candidate.steps) + (reverse && candidate.steps ? 1 : 0);
  const uint64_t waves = (checks + 31) / 32;

  for (uint64_t wave = 0; wave < waves; ++wave) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    const uint64_t sample = wave * 32 + lane;
#elif defined(__gfx1201__)
    // Adjacent samples in a group of four tend to stop at the same sorted
    // obstacle.
    constexpr unsigned width = (Types & (BoxType | CylinderType)) ? 4 : 1;
    const uint64_t sample =
        uint64_t(lane / width) * waves * width + wave * width + lane % width;
#else
    const uint64_t sample = uint64_t(lane) * waves + wave;
#endif
    bool hit = false;
    const unsigned mask = __ballot_sync(0xffffffffu, sample < checks);

    if (sample < checks) {
      const uint32_t step = uint32_t(sample) + (reverse ? 0 : 1);
      const Scalar* parent = nodes + size_t(candidate.parent) * rrt_dimension;
      hit = rrt_sample_collision<Types>(parent, candidate.q, step,
                                        candidate.steps, problem, space, scene,
                                        mask, reverse);
    }

    if (__any_sync(0xffffffffu, hit)) {
      if (lane == 0) {
        candidate.blocked = 1;
      }
      break;
    }
  }
}

struct RrtcState {
  RrtCandidate candidate;
  tenkai::RrtResult result;
  bool connecting;
  volatile bool finished;
  uint32_t round;
  uint32_t target;
  RrtTree active;  // The tree that the current round extends.
  uint32_t start_nodes;
};

template <unsigned Types = AllTypes>
__device__ __forceinline__ void rrtc_search(const RrtProblem* problems,
                                            size_t id,
                                            size_t worker,
                                            const RrtSpace& space,
                                            Scene scene,
                                            tenkai::RrtConfig config,
                                            Scalar* all_nodes,
                                            uint32_t* all_parents,
                                            RrtTree* all_trees,
                                            uint32_t* all_paths,
                                            RrtcState& state,
                                            const RrtPreparation* preparation) {
  using namespace tenkai_f32;

  const uint32_t lane = threadIdx.x % 32;
  const RrtProblem& problem = problems[id];
  Scalar* nodes = all_nodes + worker * config.max_nodes * rrt_dimension;
  uint32_t* parents = all_parents + worker * config.max_nodes;
  RrtTree* trees = all_trees + worker * config.max_nodes;
  uint32_t* path = all_paths + worker * config.max_nodes;

  RrtCandidate& candidate = state.candidate;
  tenkai::RrtResult& result = state.result;
  bool& connecting = state.connecting;
  volatile bool& finished = state.finished;
  uint32_t& round = state.round;
  uint32_t& target = state.target;
  uint32_t& start_nodes = state.start_nodes;

  if (lane == 0) {
    round = 0;
    connecting = false;
    finished = !rrt_initialize(problem, preparation[id], nodes, parents, trees,
                               result);
    if (result.path_length)
      path[0] = 0;
    start_nodes = 1;
    // The first balance check switches to the start tree.
    state.active = RrtTree::Goal;
  }
  __syncwarp();

  if (lane == 0 && !finished) {
    if (result.node_count == config.max_nodes) {
      result.status = tenkai::PlanStatus::NodeLimit;
      finished = true;
    }
  }
  __syncwarp();

  while (round < config.max_rounds && !finished) {
    // As in VAMP (tree_ratio 1), switch trees unless the other one has at
    // least twice the nodes: |a - b| / a < 1 is a + b < 3a.
    RrtTree active = state.active;
    const uint32_t grown = active == RrtTree::Start
                               ? start_nodes
                               : result.node_count - start_nodes;
    if (!connecting && result.node_count < 3 * grown) {
      active = active == RrtTree::Start ? RrtTree::Goal : RrtTree::Start;
    }
    RrtTree tree = active;
    if (connecting) {
      tree = active == RrtTree::Start ? RrtTree::Goal : RrtTree::Start;
    }

    if (connecting) {
      for (uint32_t d = lane; d < rrt_dimension; d += 32) {
        candidate.q[d] = nodes[size_t(target) * rrt_dimension + d];
      }
      if (lane == 0) {
        candidate.reaches_target = true;
      }
    } else {
      uint64_t base =
          problem.seed + uint64_t(round) * UINT64_C(0xd1342543de82ef95);
      bool biased = false;
      if (config.goal_bias == 0) {
        advance_rng(base);
      } else {
        biased = uniform01(base) < config.goal_bias;
      }
      const Scalar* bias_target =
          active == RrtTree::Start ? problem.goal : problem.start;

      for (uint32_t d = lane; d < rrt_dimension; d += 32) {
        if (biased) {
          candidate.q[d] = bias_target[d];
        } else {
          uint64_t rng = base;
          advance_rng(rng, d);
          candidate.q[d] = Scalar(double(space.lower[d]) +
                                  uniform01(rng) * (double(space.upper[d]) -
                                                    double(space.lower[d])));
        }
      }
      if (lane == 0) {
        candidate.reaches_target = biased;
      }
    }
    __syncwarp();

#if defined(__gfx1201__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    constexpr uint32_t width = 32;
#else
    const uint32_t unscanned =
        result.node_count - (connecting ? candidate.nearest.scanned : 0);
    const uint32_t width = unscanned < 32 ? 1 : 32;
#endif
    if (lane < width) {
      rrt_extend(candidate, nodes, result.node_count, space, config.step_size,
                 trees, tree, connecting ? &candidate.nearest : nullptr, width);
    }
    // Lane-zero predicates can still compile to shared loads in every lane.
    __syncwarp();

    if (lane == 0 && connecting && !candidate.steps &&
        candidate.reaches_target) {
      candidate.blocked = 0;
    }

    rrtc_check_edge<Types>(candidate, nodes, problem, space, scene,
                           tree == RrtTree::Goal);
    __syncwarp();

    if (lane == 0) {
      if (!connecting) {
        result.rounds = round + 1;
        state.active = active;
      }

      if (candidate.blocked) {
        connecting = false;
        ++round;
        if (result.node_count == config.max_nodes) {
          result.status = tenkai::PlanStatus::NodeLimit;
          finished = true;
        }
      } else if (!connecting) {
        target =
            rrt_append(candidate.q, candidate.parent, nodes, parents, result);
        trees[target] = active;
        start_nodes += active == RrtTree::Start;
        candidate.nearest = {0, 0, INFINITY};
        connecting = true;
      } else {
        uint32_t node = candidate.parent;
        if (candidate.steps) {
          if (result.node_count == config.max_nodes) {
            result.status = tenkai::PlanStatus::NodeLimit;
            finished = true;
          } else {
            node = rrt_append(candidate.q, candidate.parent, nodes, parents,
                              result);
            trees[node] = tree;
            start_nodes += tree == RrtTree::Start;
          }
        }

        if (!finished && candidate.reaches_target) {
          const uint32_t start = active == RrtTree::Start ? target : node;
          const uint32_t goal = active == RrtTree::Goal ? target : node;
          rrt_start_path(start, parents, path, result);
          for (uint32_t n = goal; n != parents[n];) {
            n = parents[n];
            path[result.path_length++] = n;
          }
          finished = true;
        }

        if (!finished && result.node_count == config.max_nodes) {
          result.status = tenkai::PlanStatus::NodeLimit;
          finished = true;
        }
      }
    }
    __syncwarp();
  }
}

}  // namespace tenkai_f32

extern "C" __global__ void tenkai_rrtc_prepare(
    const tenkai_f32::RrtProblem* problems,
    size_t problem_count,
    tenkai_f32::RrtSpace space,
    tenkai_f32::Scene scene,
    tenkai_f32::RrtPreparation* preparation,
    uint32_t* next_problem) {
  using namespace tenkai_f32;

  const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id == 0) {
    *next_problem = 0;
  }
  if (id >= problem_count) {
    return;
  }

  const RrtProblem& problem = problems[id];
  RrtPreparation initial = RrtPreparation::Search;
  if (!rrt_in_bounds(problem.start, space) ||
      rrt_collision(problem.start, space, scene, problem.environment_id)) {
    initial = RrtPreparation::InvalidStart;
  } else if (!rrt_in_bounds(problem.goal, space) ||
             rrt_collision(problem.goal, space, scene, problem.environment_id,
                           true)) {
    initial = RrtPreparation::InvalidGoal;
  }

  preparation[id] = initial;
}

template <unsigned Types = tenkai_f32::AllTypes>
__global__
__launch_bounds__(128, tenkai_f32::rrtc_min_blocks(Types)) void tenkai_rrtc(
    const tenkai_f32::RrtProblem* problems,
    size_t problem_count,
    size_t worker_count,
    tenkai_f32::RrtSpace space,
    tenkai_f32::Scene scene,
    tenkai::RrtConfig config,
    tenkai_f32::Scalar* all_nodes,
    uint32_t* all_parents,
    tenkai_f32::RrtTree* all_trees,
    uint32_t* all_paths,
    tenkai::RrtResult* results,
    const tenkai_f32::RrtPreparation* preparation,
    uint32_t* next_problem,
    tenkai_f32::PathOutput paths,
    tenkai::ShortcutConfig shortcut) {
  using namespace tenkai_f32;

  __shared__ RrtcState states[4];
  auto& state = states[threadIdx.x / 32];
  // Each warp is a worker that owns one slot of search storage.
  const size_t worker = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
  if (worker >= worker_count) {
    return;
  }

  // A finished plan must not strand its warp behind another plan in the block.
  for (;;) {
    const uint32_t id = next_problem_id(next_problem);
    if (id >= problem_count) {
      return;
    }

    rrtc_search<Types>(problems, id, worker, space, scene, config, all_nodes,
                       all_parents, all_trees, all_paths, state, preparation);
    __syncwarp();

    const uint32_t vertex_count = emit_path(
        paths, id, all_nodes + worker * config.max_nodes * rrt_dimension,
        all_paths + worker * config.max_nodes, state.result.path_length,
        shortcut);
    if (threadIdx.x % 32 == 0) {
      tenkai::RrtResult result = state.result;
      result.path_length = vertex_count;
      results[id] = result;
    }
    __syncwarp();
  }
}

// Separate kernels keep shortcut collision checks from increasing the search
// kernel's register requirements.
__global__ void __launch_bounds__(128, tenkai_f32::shortcut_min_blocks)
    tenkai_shortcut(const tenkai_f32::RrtProblem* problems,
                    size_t problem_count,
                    tenkai_f32::RrtSpace space,
                    tenkai_f32::Scene scene,
                    tenkai_f32::PathOutput output,
                    tenkai::ShortcutConfig config,
                    tenkai::RrtResult* results) {
  using namespace tenkai_f32;

  const size_t id = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
  if (id >= problem_count)
    return;
  const uint32_t vertex_count = results[id].path_length;
  if (vertex_count < 3)
    return;
  const uint64_t offset = output.offsets[id];
  const uint64_t steps =
      config.max_steps == UINT32_MAX ? vertex_count : config.max_steps;
  if (offset + vertex_count + steps > output.capacity)
    return;

  __shared__ ShortcutState states[4];
  const uint32_t shortened = states[threadIdx.x / 32].shorten(
      output.coordinates + offset * rrt_dimension, output.distances + offset,
      vertex_count, problems[id].environment_id, problems[id].seed, space,
      scene, config);
  if (threadIdx.x % 32 == 0)
    results[id].path_length = shortened;
}

#endif
