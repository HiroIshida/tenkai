#ifndef tenkai_f32_RRT_ERTC_INCLUDED
#define tenkai_f32_RRT_ERTC_INCLUDED
#include "common.cuh"
#include "path_batch.cuh"

namespace tenkai_f32 {
// All problems read the same waypoints. A phase is an index into this array.
struct ErtExperience {
  const Scalar* points;
  uint32_t last;
  uint32_t min_inc;
  uint32_t max_inc;
  double eps;
};

// Always ordered along the solution, even when growing from the goal.
struct ErtSegment {
  uint32_t from;
  uint32_t to;
};

struct ErtSearch {
  const ErtExperience& experience;
  const RrtProblem& problem;
  const RrtSpace& space;
  Scalar* nodes;
  uint32_t* parents;
  RrtTree* trees;
  uint32_t* phases;
  uint32_t* selections;

  template <unsigned Types>
  __device__ tenkai::RrtResult solve(
      const tenkai::RrtConfig& config,
      Scene scene,
      RrtPreparation initial,
      PathOutput output,
      size_t id,
      const tenkai::ShortcutConfig& shortcut) const {
    tenkai::RrtResult result;
    ErtSegment segment{0, 1};
    if (rrt_initialize(problem, initial, nodes, parents, trees, result)) {
      if (threadIdx.x % 32 == 0) {
        phases[0] = 0;
        phases[1] = experience.last;
        selections[0] = selections[1] = 0;
      }
      __syncwarp();
      segment = search<Types>(config, scene, result);
    }

    Scalar* path = reserve_path(output, id, result.path_length, shortcut);
    if (path && result.path_length)
      write_path(segment, path, result.path_length);
    return result;
  }

  template <unsigned Types>
  __device__ ErtSegment search(const tenkai::RrtConfig& config,
                               Scene scene,
                               tenkai::RrtResult& result) const {
    const uint32_t lane = threadIdx.x % 32;
    ErtSegment segment{0, 1};
    bool exploring = false;
    for (;;) {
      // The root-to-root connection is the mapped experience itself.
      if (valid<Types>(segment, scene)) {
        if (!exploring) {
          result.status = tenkai::PlanStatus::Success;
          result.path_length = phases[segment.from] + span(segment) +
                               (experience.last - phases[segment.to]) + 1;
          return segment;
        }

        const uint32_t added = result.node_count++;
        const bool forward = trees[added] == RrtTree::Start;
        const RrtTree other = forward ? RrtTree::Goal : RrtTree::Start;
        RrtNearestCache nearest{forward ? 1u : 0u, 0, INFINITY};
        rrt_nearest(node(added), nodes, result.node_count, trees, other,
                    nearest, 32);
        const uint32_t target = warp_broadcast(nearest.node);
        if (lane == 0)
          ++selections[target];
        segment =
            forward ? ErtSegment{added, target} : ErtSegment{target, added};
        exploring = false;
        continue;
      }

      if (result.node_count == config.max_nodes) {
        result.status = tenkai::PlanStatus::NodeLimit;
        break;
      }
      if (result.rounds == config.max_rounds)
        break;

      const bool forward = result.rounds % 2 == 0;
      uint64_t rng = problem.seed +
                     uint64_t(result.rounds++) * UINT64_C(0xd1342543de82ef95);
      const uint32_t parent = select(forward ? RrtTree::Start : RrtTree::Goal,
                                     result.node_count, uniform01(rng));
      const uint32_t phase = phases[parent];
      const uint32_t remaining = forward ? experience.last - phase : phase;
      const uint32_t lo = min(remaining, experience.min_inc);
      const uint32_t hi = min(remaining, experience.max_inc);
      const uint32_t inc = lo + uint32_t(uniform01(rng) * (hi - lo + 1));
      exploring = inc < remaining;
      uint32_t target = forward ? 1 : 0;
      if (exploring) {
        // A rejected proposal leaves the next node slot available for reuse.
        target = result.node_count;
        sample(target, parent, forward ? phase + inc : phase - inc,
               experience.eps * (double(inc) / experience.last), rng);
      }
      __syncwarp();
      segment =
          forward ? ErtSegment{parent, target} : ErtSegment{target, parent};
    }
    return segment;
  }

  __device__ Scalar* node(uint32_t i) const {
    return nodes + size_t(i) * rrt_dimension;
  }

  struct Weights {
    uint32_t mask;
    double value;
  };

  __device__ Weights weights(RrtTree tree, uint32_t count, size_t base) const {
    const size_t i = base + threadIdx.x % 32;
    const bool active = i < count && trees[i] == tree;
    const double value = active ? 1.0 / (1.0 + 100.0 * selections[i]) : 0;
    return {__ballot_sync(0xffffffffu, active), value};
  }

  __device__ uint32_t select(RrtTree tree, uint32_t count, double draw) const {
    // The previous nearest-node update was made by lane zero.
    __syncwarp();
    // Sum in insertion order so a fixed seed keeps the same search.
    const Weights first = weights(tree, count, 0);
    double total = 0;
    for (size_t base = 0; base < count; base += 32) {
      const auto w = base ? weights(tree, count, base) : first;
      for (unsigned mask = w.mask; mask; mask &= mask - 1)
        total += __shfl_sync(0xffffffffu, w.value, __ffs(mask) - 1);
    }
    double threshold = draw * total;
    uint32_t selected = 0;
    for (size_t base = 0; base < count; base += 32) {
      const auto w = base ? weights(tree, count, base) : first;
      for (unsigned mask = w.mask; mask; mask &= mask - 1) {
        const uint32_t j = __ffs(mask) - 1;
        selected = uint32_t(base) + j;
        threshold -= __shfl_sync(0xffffffffu, w.value, j);
        if (threshold <= 0)
          break;
      }
      if (threshold <= 0)
        break;
    }
    if (threadIdx.x % 32 == 0)
      ++selections[selected];
    return warp_broadcast(selected);
  }

  __device__ Scalar mapped(uint32_t phase, uint32_t d) const {
    if (phase == 0)
      return problem.start[d];
    if (phase == experience.last)
      return problem.goal[d];
    const Scalar* path = experience.points;
    const Scalar t = Scalar(phase) / Scalar(experience.last);
    const Scalar start = problem.start[d] - path[d];
    const Scalar goal =
        problem.goal[d] - path[size_t(experience.last) * rrt_dimension + d];
    const Scalar q =
        path[size_t(phase) * rrt_dimension + d] + (start + t * (goal - start));
    return fminf(space.upper[d], fmaxf(space.lower[d], q));
  }

  __device__ void sample(uint32_t i,
                         uint32_t parent,
                         uint32_t phase,
                         double radius,
                         uint64_t rng) const {
    const uint32_t lane = threadIdx.x % 32;
    for (uint32_t d = lane; d < rrt_dimension; d += 32) {
      const Scalar shift = node(parent)[d] - mapped(phases[parent], d);
      const Scalar center = fminf(
          space.upper[d], fmaxf(space.lower[d], mapped(phase, d) + shift));
      const double lower = fmax(double(space.lower[d]), center - radius);
      const double upper = fmin(double(space.upper[d]), center + radius);
      uint64_t stream = rng;
      advance_rng(stream, d);
      node(i)[d] = Scalar(lower + uniform01(stream) * (upper - lower));
    }
    if (lane == 0) {
      parents[i] = parent;
      trees[i] = trees[parent];
      phases[i] = phase;
      selections[i] = 0;
    }
  }

  // Trees may meet at the same phase or cross before connecting.
  __device__ uint32_t span(ErtSegment segment) const {
    const uint32_t a = phases[segment.from];
    const uint32_t b = phases[segment.to];
    return a == b ? 1 : (a < b ? b - a : a - b);
  }

  __device__ void vertex(ErtSegment segment,
                         uint32_t i,
                         uint32_t length,
                         Scalar* q) const {
    const Scalar* a = node(segment.from);
    const Scalar* b = node(segment.to);
    if (i == 0 || i == length) {
      for (uint32_t d = 0; d < rrt_dimension; ++d)
        q[d] = i == 0 ? a[d] : b[d];
      return;
    }
    const uint32_t begin = phases[segment.from];
    const uint32_t end = phases[segment.to];
    const uint32_t phase = begin < end ? begin + i : begin - i;
    const Scalar t = Scalar(i) / Scalar(length);
    for (uint32_t d = 0; d < rrt_dimension; ++d) {
      const Scalar left = a[d] - mapped(begin, d);
      const Scalar right = b[d] - mapped(end, d);
      q[d] = mapped(phase, d) + (left + t * (right - left));
    }
  }

  template <unsigned Types>
  __device__ bool valid(ErtSegment segment, Scene scene) const {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t length = span(segment);
    // Start at the middle so both halves can reject a long connection early.
    // Each half uses up to 16 lanes for the vertices of 15 adjacent edges.
    const uint32_t split = length / 2;
    for (uint32_t base = 0; base < length - split; base += 15) {
      const uint32_t left = min(15u, split - base);
      const uint32_t right = min(15u, length - split - base);
      const uint32_t edges = left + right;
      const uint32_t i = lane <= left
                             ? split - base - left + lane
                             : split + base + min(right, lane - left - 1);
      Scalar q[rrt_dimension];
      vertex(segment, i, length, q);
      if (__any_sync(0xffffffffu, !rrt_in_bounds(q, space)))
        return false;

      // Both groups include their own first vertex.
      const uint32_t edge = lane % edges;
      const uint32_t source = edge + (edge >= left);
      Scalar a[rrt_dimension], b[rrt_dimension];
      for (uint32_t d = 0; d < rrt_dimension; d++) {
        a[d] = __shfl_sync(0xffffffffu, q[d], source);
        b[d] = __shfl_sync(0xffffffffu, q[d], source + 1);
      }
      const uint32_t steps = rrt_steps(a, b, space);
      const bool last = edge + 1 == edges && base + right == length - split;
      const uint64_t checks = uint64_t(steps) + last;
      const uint32_t width = 1 + (31 - edge) / edges;
      for (uint64_t step = lane / edges;; step += width) {
        const unsigned mask = __ballot_sync(0xffffffffu, step < checks);
        if (!mask)
          break;
        bool hit = false;
        if (step < checks)
          hit = rrt_sample_collision<Types>(a, b, uint32_t(step), steps,
                                            problem, space, scene, mask);
        if (__any_sync(0xffffffffu, hit))
          return false;
      }
    }
    return true;
  }

  // Storing all intermediate waypoints per tree node would scale with path
  // length.
  __device__ void write_segment(ErtSegment segment,
                                Scalar* path,
                                uint32_t offset) const {
    const uint32_t length = span(segment);
    for (uint32_t i = threadIdx.x % 32; i < length; i += 32)
      vertex(segment, i, length, path + size_t(offset + i) * rrt_dimension);
  }

  __device__ void write_path(ErtSegment bridge,
                             Scalar* path,
                             uint32_t length) const {
    if (length > 1) {
      write_segment(bridge, path, phases[bridge.from]);
      for (uint32_t n = bridge.from; n != 0; n = parents[n])
        write_segment({parents[n], n}, path, phases[parents[n]]);
      for (uint32_t n = bridge.to; n != 1; n = parents[n])
        write_segment({n, parents[n]}, path,
                      length - 1 - (experience.last - phases[n]));
    }
    for (uint32_t d = threadIdx.x % 32; d < rrt_dimension; d += 32)
      path[size_t(length - 1) * rrt_dimension + d] = problem.goal[d];
  }
};
}  // namespace tenkai_f32

template <unsigned Types>
#ifdef __HIPCC__
__global__ void __launch_bounds__(128, 8)
#else
__global__ void __launch_bounds__(128)
#endif
    tenkai_ertc(const tenkai_f32::RrtProblem* problems,
                size_t problem_count,
                size_t worker_count,
                tenkai_f32::RrtSpace space,
                tenkai_f32::Scene scene,
                tenkai::RrtConfig config,
                tenkai_f32::ErtExperience experience,
                tenkai_f32::Scalar* nodes,
                uint32_t* parents,
                tenkai_f32::RrtTree* trees,
                uint32_t* phases,
                uint32_t* selections,
                tenkai::RrtResult* results,
                const tenkai_f32::RrtPreparation* preparation,
                uint32_t* next_problem,
                tenkai_f32::PathOutput output,
                tenkai::ShortcutConfig shortcut) {
  using namespace tenkai_f32;
  const size_t worker = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
  if (worker >= worker_count)
    return;
  const size_t offset = worker * config.max_nodes;
  for (;;) {
    const uint32_t id = next_problem_id(next_problem);
    if (id >= problem_count)
      return;
    const ErtSearch search{experience,
                           problems[id],
                           space,
                           nodes + offset * rrt_dimension,
                           parents + offset,
                           trees + offset,
                           phases + offset,
                           selections + offset};
    const auto result = search.solve<Types>(config, scene, preparation[id],
                                            output, id, shortcut);
    if (threadIdx.x % 32 == 0)
      results[id] = result;
    __syncwarp();
  }
}
#endif
