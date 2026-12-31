#ifndef tenkai_f32_RRT_COMMON_INCLUDED
#define tenkai_f32_RRT_COMMON_INCLUDED
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "generated_model.cuh"
#include "types.hpp"

namespace tenkai_f32 {
// The norm bounding each interpolation segment, after scaling by resolution.
enum class RrtNorm : uint32_t { L2, LInf };

struct RrtSpace {
  Scalar lower[rrt_dimension];
  Scalar upper[rrt_dimension];
  Scalar resolution[rrt_dimension];
  Scalar reference[rrt_fk_dof];
  RrtNorm norm;
};

struct RrtProblem {
  uint32_t environment_id;
  uint64_t seed;
  Scalar start[rrt_dimension];
  Scalar goal[rrt_dimension];
};

enum class RrtTree : uint8_t { Start, Goal };

// Lane 0's value; on HIP it lands in a scalar register, so code derived from
// it can use scalar loads and branches.
__device__ __forceinline__ uint32_t warp_broadcast(uint32_t value) {
#ifdef __HIPCC__
  return __builtin_amdgcn_readfirstlane(value);
#else
  return __shfl_sync(0xffffffffu, value, 0);
#endif
}

enum class RrtPreparation : unsigned char { Search, InvalidStart, InvalidGoal };

__device__ inline uint32_t next_problem_id(uint32_t* next_problem) {
  uint32_t id = 0;
  if (threadIdx.x % 32 == 0)
    id = atomicAdd(next_problem, 1);
  return warp_broadcast(id);
}

struct RrtNearestCache {
  uint32_t node;
  uint32_t scanned;
  Scalar squared_distance;
};

struct RrtCandidate {
  Scalar q[rrt_dimension];
  uint32_t parent;
  uint32_t steps;
  unsigned int blocked;
  bool reaches_target;
  RrtNearestCache nearest;
};

__device__ inline void advance_rng(uint64_t& state, uint64_t draws = 1) {
  state += draws * UINT64_C(0x9e3779b97f4a7c15);
}

__device__ inline uint64_t splitmix64(uint64_t& state) {
  advance_rng(state);
  uint64_t z = state;
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}

__device__ inline double uniform01(uint64_t& state) {
  return double(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

__device__ inline bool rrt_in_bounds(const Scalar* q, const RrtSpace& space) {
  for (uint32_t d = 0; d < rrt_dimension; ++d) {
    if (!(q[d] >= space.lower[d] && q[d] <= space.upper[d])) {
      return false;
    }
  }

  return true;
}

__device__ inline bool rrt_collision(const Scalar* q,
                                     const RrtSpace& space,
                                     Scene scene,
                                     uint32_t environment_id,
                                     bool moving_only = false) {
  const uint32_t controls[rrt_dimension] = {TPL_CONTROLS};
  Scalar full[rrt_fk_dof];
  for (uint32_t d = 0; d < rrt_fk_dof; ++d) {
    full[d] = space.reference[d];
  }
  for (uint32_t d = 0; d < rrt_dimension; ++d) {
    full[controls[d]] = q[d];
  }

  return moving_only ? tenkai_collision_moving(full, scene, environment_id)
                     : tenkai_collision_one(full, scene, environment_id);
}

template <unsigned Types>
__device__ __forceinline__ bool rrt_sample_collision(const Scalar* from,
                                                     const Scalar* to,
                                                     uint32_t step,
                                                     uint32_t steps,
                                                     const RrtProblem& problem,
                                                     const RrtSpace& space,
                                                     Scene scene,
                                                     unsigned mask,
                                                     bool reverse = false) {
  const Scalar ratio = Scalar(step) / Scalar(steps);
  const uint32_t controls[rrt_dimension] = {TPL_CONTROLS};
  Scalar full[rrt_fk_dof];
  for (uint32_t d = 0; d < rrt_fk_dof; ++d) {
    full[d] = space.reference[d];
  }
  for (uint32_t d = 0; d < rrt_dimension; ++d) {
    // Selecting pointers would merge global and shared loads on reverse edges.
    const Scalar a = from[d], b = to[d];
    const Scalar start = reverse ? b : a, end = reverse ? a : b;
    full[controls[d]] = step == steps ? end
                        : step == 0   ? start
                                      : start + ratio * (end - start);
  }

  return tenkai_collision_moving<true, Types>(full, scene,
                                              problem.environment_id, mask);
}

template <typename Component>
__device__ inline uint32_t rrt_step_count(RrtNorm norm, Component scaled) {
  Scalar value = 0;
  for (uint32_t d = 0; d < rrt_dimension; ++d) {
#if defined(__gfx1201__)
    // Match scalar gfx1201 rounding at integer step boundaries. The second
    // square is rounded before the first is fused into the sum.
    const Scalar x = scaled(rrt_dimension > 1 && d < 2 ? d ^ 1 : d);
    value = norm == RrtNorm::L2 ? fmaf(x, x, value) : fmaxf(value, x);
#else
    const Scalar x = scaled(d);
    value = norm == RrtNorm::L2 ? value + x * x : fmaxf(value, x);
#endif
  }
  if (norm == RrtNorm::L2)
    value = sqrtf(value);
  return static_cast<uint32_t>(fmaxf(1.f, ceilf(value)));
}

__device__ inline uint32_t rrt_steps(const Scalar* a,
                                     const Scalar* b,
                                     const RrtSpace& space) {
  return rrt_step_count(space.norm, [&](uint32_t d) {
    return fabsf(b[d] - a[d]) / space.resolution[d];
  });
}

__device__ inline Scalar rrt_squared_distance(const Scalar* a,
                                              const Scalar* b) {
  Scalar distance = 0;
  for (uint32_t d = 0; d < rrt_dimension; ++d) {
    const Scalar delta = a[d] - b[d];
    distance += delta * delta;
  }
  return distance;
}

__device__ inline unsigned int rrt_group_mask(uint32_t width) {
  return (0xffffffffu >> (32 - width)) << ((threadIdx.x % 32) & ~(width - 1));
}

#if defined(__gfx1201__)
#if __has_builtin(__builtin_amdgcn_wave_reduce_min_u32)
#define TENKAI_RRT_WAVE_MIN
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TENKAI_RRT_WAVE_MIN
#endif

#ifdef TENKAI_RRT_WAVE_MIN
__device__ inline uint32_t rrt_warp_min(uint32_t value) {
#ifdef __HIPCC__
  return __builtin_amdgcn_wave_reduce_min_u32(value, 0);
#else
  return __reduce_min_sync(0xffffffffu, value);
#endif
}
#endif

// Width is a power of two in [1, 32]. The shuffle fallback only produces a
// result in the first lane of each aligned group.
__device__ inline void rrt_nearest(const Scalar* q,
                                   const Scalar* nodes,
                                   uint32_t snapshot_size,
                                   const RrtTree* trees,
                                   RrtTree tree,
                                   RrtNearestCache& nearest,
                                   uint32_t width = 1) {
  const uint32_t lane = threadIdx.x & (width - 1);
  Scalar best_distance = nearest.squared_distance;
  uint32_t best_node = nearest.node;

  // With an unchanged target and tree, only appended nodes can improve the
  // answer.
#if defined(__gfx1201__)
#pragma unroll 2
#endif
  for (uint64_t n = uint64_t(nearest.scanned) + lane; n < snapshot_size;
       n += width) {
    // Let the wave issue the coordinate loads without waiting for the tree tag.
    const bool eligible = trees[n] == tree;
    if (width == 1 && !eligible)
      continue;
    const Scalar distance =
        rrt_squared_distance(nodes + size_t(n) * rrt_dimension, q);
    if (distance < best_distance && eligible) {
      best_distance = distance;
      best_node = uint32_t(n);
    }
  }

#ifdef TENKAI_RRT_WAVE_MIN
  if (width == 32) {
    // Nonnegative squared distances have the same ordering as their FP32 bits.
    const uint32_t bits = float_encoding(best_distance);
    const uint32_t minimum = rrt_warp_min(bits);
    const uint32_t node =
        rrt_warp_min(bits == minimum ? best_node : UINT32_MAX);
    nearest = {node, snapshot_size, encoded_float(minimum)};
    return;
  }
#endif
  if (width > 1) {
    const unsigned int mask = rrt_group_mask(width);
    for (uint32_t offset = width / 2; offset; offset /= 2) {
      const Scalar distance =
          __shfl_down_sync(mask, best_distance, offset, width);
      const uint32_t node = __shfl_down_sync(mask, best_node, offset, width);

      // Equal distances retain the earliest node, matching the serial scan.
      if (lane + offset < width &&
          (distance < best_distance ||
           (distance == best_distance && node < best_node))) {
        best_distance = distance;
        best_node = node;
      }
    }
  }

  nearest = {best_node, snapshot_size, best_distance};
}

template <uint32_t Width>
__device__ inline void rrt_steer(RrtCandidate& candidate,
                                 const Scalar* parent,
                                 Scalar best_distance,
                                 const RrtSpace& space,
                                 double step_size) {
  const uint32_t lane = threadIdx.x & (Width - 1);
  const bool unit = step_size == 1.0;
  const Scalar distance = unit ? best_distance : sqrtf(best_distance);
  const bool reached = distance <= Scalar(step_size);
  const Scalar ratio = reached ? 1.f
                       : unit  ? __frsqrt_rn(best_distance)
                               : Scalar(step_size) / distance;

  bool moved = false;
  Scalar scaled = 0;
  for (uint32_t d = lane; d < rrt_dimension; d += Width) {
    const Scalar a = parent[d], b = candidate.q[d];
    const Scalar next = reached ? b : a + ratio * (b - a);
    candidate.q[d] = next;
    moved |= next != a;
    if (Width == 32)
      scaled = fabsf(next - a) / space.resolution[d];
  }

  uint32_t steps;
  if (Width == 32) {
    moved = __any_sync(0xffffffffu, moved);
    steps = rrt_step_count(space.norm, [=](uint32_t d) {
      return __shfl_sync(0xffffffffu, scaled, d);
    });
  } else {
    steps = rrt_steps(parent, candidate.q, space);
  }
  if (lane == 0) {
    candidate.reaches_target &= reached;
    candidate.blocked = !moved;
    candidate.steps = moved ? steps : 0;
  }
}

// Parallel callers share candidate/cache and initialize them before the group
// enters.
__device__ inline void rrt_extend(RrtCandidate& candidate,
                                  const Scalar* nodes,
                                  uint32_t snapshot_size,
                                  const RrtSpace& space,
                                  double step_size,
                                  const RrtTree* trees,
                                  RrtTree tree,
                                  RrtNearestCache* cache = nullptr,
                                  uint32_t width = 1) {
  RrtNearestCache nearest = cache ? *cache : RrtNearestCache{0, 0, INFINITY};
  rrt_nearest(candidate.q, nodes, snapshot_size, trees, tree, nearest, width);

  // Shuffles do not fence the other lanes' reads of the query and shared cache.
  if (width > 1) {
    __syncwarp(rrt_group_mask(width));
  }

  const bool leader = (threadIdx.x & (width - 1)) == 0;
  if (leader) {
    if (cache)
      *cache = nearest;
    candidate.parent = nearest.node;
  }

#ifdef TENKAI_RRT_WAVE_MIN
  const bool parallel = width == 32 && rrt_dimension <= 32;
#else
  constexpr bool parallel = false;
#endif
  const Scalar* parent = nodes + size_t(nearest.node) * rrt_dimension;
  if (parallel) {
    rrt_steer<32>(candidate, parent, nearest.squared_distance, space,
                  step_size);
  } else if (leader) {
    rrt_steer<1>(candidate, parent, nearest.squared_distance, space, step_size);
  }
  if (width > 1) {
    __syncwarp(rrt_group_mask(width));
  }
}

#undef TENKAI_RRT_WAVE_MIN

__device__ inline uint32_t rrt_append(const Scalar* q,
                                      uint32_t parent,
                                      Scalar* nodes,
                                      uint32_t* parents,
                                      tenkai::RrtResult& result) {
  const uint32_t node = result.node_count++;
  for (uint32_t d = 0; d < rrt_dimension; ++d) {
    nodes[size_t(node) * rrt_dimension + d] = q[d];
  }
  parents[node] = parent;

  return node;
}

__device__ inline bool rrt_initialize(const RrtProblem& problem,
                                      RrtPreparation initial,
                                      Scalar* nodes,
                                      uint32_t* parents,
                                      RrtTree* trees,
                                      tenkai::RrtResult& result) {
  if (initial != RrtPreparation::Search) {
    result = {initial == RrtPreparation::InvalidStart
                  ? tenkai::PlanStatus::InvalidStart
                  : tenkai::PlanStatus::InvalidGoal,
              0, 0, 0};
    return false;
  }

  if (threadIdx.x % 32 == 0) {
    for (uint32_t d = 0; d < rrt_dimension; ++d) {
      nodes[d] = problem.start[d];
      nodes[rrt_dimension + d] = problem.goal[d];
    }
    parents[0] = 0;
    parents[1] = 1;
    trees[0] = RrtTree::Start;
    trees[1] = RrtTree::Goal;
  }
  bool equal = true;
  for (uint32_t d = 0; d < rrt_dimension; ++d)
    equal &= problem.start[d] == problem.goal[d];
  result = equal ? tenkai::RrtResult{tenkai::PlanStatus::Success, 2, 0, 1}
                 : tenkai::RrtResult{tenkai::PlanStatus::RoundLimit, 2, 0, 0};
  return !equal;
}

__device__ inline void rrt_start_path(uint32_t node,
                                      const uint32_t* parents,
                                      uint32_t* path,
                                      tenkai::RrtResult& result) {
  result.status = tenkai::PlanStatus::Success;
  for (uint32_t n = node;; n = parents[n]) {
    path[result.path_length++] = n;
    if (n == parents[n]) {
      break;
    }
  }

  for (uint32_t i = 0; i < result.path_length / 2; ++i) {
    const uint32_t other = result.path_length - 1 - i;
    const uint32_t value = path[i];
    path[i] = path[other];
    path[other] = value;
  }
}

}  // namespace tenkai_f32
#endif
