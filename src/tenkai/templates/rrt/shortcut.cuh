#ifndef tenkai_f32_SHORTCUT_INCLUDED
#define tenkai_f32_SHORTCUT_INCLUDED
#include "common.cuh"

namespace tenkai {
struct ShortcutConfig {
  // UINT32_MAX selects the input vertex count independently for each path.
  uint32_t max_steps = UINT32_MAX;
  uint32_t max_empty_steps = UINT32_MAX;
  double range_ratio = 0.33;
  double snap_to_vertex = 0.005;
};
}  // namespace tenkai

namespace tenkai_f32 {
struct ShortcutPoint {
  Scalar q[rrt_dimension];
  uint32_t left;
  uint32_t right;
  double ratio;

  __device__ void locate(const double* cumulative,
                         uint32_t vertex_count,
                         double position,
                         double snap_distance) {
    uint32_t begin = 0;
    uint32_t end = vertex_count;
    while (begin < end) {
      const uint32_t middle = begin + (end - begin) / 2;
      if (cumulative[middle] <= position) {
        begin = middle + 1;
      } else {
        end = middle;
      }
    }

    left = begin ? begin - 1 : 0;
    right = left + (left + 1 < vertex_count);
    const double before = position - cumulative[left];
    const double after = cumulative[right] - position;
    ratio = 0;
    if (before == 0 || (before <= after && before < snap_distance)) {
      right = left;
    } else if (after == 0 || after < snap_distance) {
      left = right;
    } else {
      ratio = before / (cumulative[right] - cumulative[left]);
    }
  }
};

__device__ inline double shortcut_ratio(uint32_t sample,
                                        uint32_t segments,
                                        double reciprocal) {
  // Multiplication alone can round differently from double division.
  const double estimate = double(sample) * reciprocal;
  const double remainder = fma(-estimate, double(segments), double(sample));
  return fma(remainder, reciprocal, estimate);
}

struct ShortcutState {
  enum Metric : uint32_t { LeftEdge, DirectEdge, RightEdge, CollisionSteps };
  uint32_t segments;
  double edge_lengths[3];
  double joint_delta[rrt_dimension];
  ShortcutPoint a;
  ShortcutPoint b;

  // Each trial needs the updated arc lengths. Both buffers must have room
  // for up to one extra vertex per trial.
  __device__ uint32_t shorten(Scalar* __restrict__ path,
                              double* __restrict__ cumulative,
                              uint32_t vertex_count,
                              uint32_t environment_id,
                              uint64_t rng,
                              const RrtSpace& space,
                              Scene scene,
                              const tenkai::ShortcutConfig& config) {
    vertex_count = warp_broadcast(vertex_count);
    environment_id = warp_broadcast(environment_id);
    const uint32_t max_steps =
        config.max_steps == UINT32_MAX ? vertex_count : config.max_steps;
    const uint32_t max_empty_steps = config.max_empty_steps == UINT32_MAX
                                         ? vertex_count
                                         : config.max_empty_steps;
    uint32_t empty_steps = 0;

    // Lanes 0 and 1 take alternating draws from the same per-path stream.
    const uint32_t lane = threadIdx.x % 32;
    if (lane == 1)
      advance_rng(rng);

    if (lane == 0 && vertex_count)
      cumulative[0] = 0;
    __syncwarp();
    update_cumulative_distances(path, 1, vertex_count, cumulative);

    for (uint32_t step = 0; step < max_steps && empty_steps < max_empty_steps;
         ++step) {
      if (vertex_count < 3 || cumulative[vertex_count - 1] == 0)
        break;

      sample_endpoints(cumulative, vertex_count, config, rng);
      if (prepare_candidate(path, cumulative, space) &&
          !collides(space, scene, environment_id)) {
        vertex_count = warp_broadcast(splice(path, vertex_count));
        update_cumulative_distances(path, warp_broadcast(a.left) + 1,
                                    vertex_count, cumulative);
        empty_steps = 0;
      } else {
        ++empty_steps;
      }
      __syncwarp();
    }
    return vertex_count;
  }

  __device__ void sample_endpoints(const double* cumulative,
                                   uint32_t vertex_count,
                                   const tenkai::ShortcutConfig& config,
                                   uint64_t& rng) {
    const uint32_t lane = threadIdx.x % 32;
    const double uniform = uniform01(rng);
    advance_rng(rng);
    const double u = __shfl_sync(0xffffffffu, uniform, 0);
    const double v = __shfl_sync(0xffffffffu, uniform, 1);
    if (lane < 2) {
      const double total = cumulative[vertex_count - 1];
      const double first = u * total;
      const double range = config.range_ratio * total;
      const double lower = fmax(0.0, first - range);
      const double upper = fmin(total, first + range);
      const double second = lower + v * (upper - lower);
      const double position =
          lane == 0 ? fmin(first, second) : fmax(first, second);
      ShortcutPoint& point = lane == 0 ? a : b;
      point.locate(cumulative, vertex_count, position,
                   config.snap_to_vertex * total);
    }
    __syncwarp();
  }

  __device__ bool prepare_candidate(const Scalar* path,
                                    const double* cumulative,
                                    const RrtSpace& space) {
    if (!warp_broadcast(a.left + 1 < b.right))
      return false;

    measure_candidate(path, space);
    bool accept = false;
    if (threadIdx.x % 32 == 0) {
      const double replacement = edge_lengths[LeftEdge] +
                                 edge_lengths[DirectEdge] +
                                 edge_lengths[RightEdge];
      accept = replacement <= cumulative[b.right] - cumulative[a.left];
    }
    return warp_broadcast(accept);
  }

  __device__ void measure_candidate(const Scalar* __restrict__ path,
                                    const RrtSpace& space) {
    // The outer edge groups interpolate A and B once for all four groups.
    constexpr uint32_t width = 8;
    const auto metric = static_cast<Metric>((threadIdx.x % 32) / width);
    const uint32_t lane = threadIdx.x % width;
    const bool count_steps = metric == CollisionSteps;
    const bool max_norm = count_steps && space.norm == RrtNorm::LInf;
    double norm = 0;
    for (uint32_t base = 0; base < rrt_dimension; base += width) {
      const uint32_t joint = base + lane;
      double from = 0;
      double to = 0;
      Scalar q = 0;
      if (joint < rrt_dimension &&
          (metric == LeftEdge || metric == RightEdge)) {
        ShortcutPoint& point = metric == LeftEdge ? a : b;
        from = path[size_t(point.left) * rrt_dimension + joint];
        to = path[size_t(point.right) * rrt_dimension + joint];
        q = Scalar(from + point.ratio * (to - from));
        point.q[joint] = q;
      }

      const double qa = __shfl_sync(0xffffffffu, q, LeftEdge * width + lane);
      const double qb = __shfl_sync(0xffffffffu, q, RightEdge * width + lane);
      double delta;
      if (metric == LeftEdge)
        delta = qa - from;
      else if (metric == RightEdge)
        delta = to - qb;
      else
        delta = qb - qa;
      if (metric == DirectEdge && joint < rrt_dimension)
        joint_delta[joint] = delta;
      if (count_steps && joint < rrt_dimension)
        delta = fabs(delta) / double(space.resolution[joint]);

      // A parallel reduction would change rounding and shortcut acceptance.
      for (uint32_t d = 0; d < width && base + d < rrt_dimension; ++d) {
        const double value = __shfl_sync(0xffffffffu, delta, d, width);
        norm = max_norm ? fmax(norm, value) : norm + value * value;
      }
    }
    if (lane == 0) {
      const double distance = max_norm ? norm : sqrt(norm);
      if (count_steps)
        segments = static_cast<uint32_t>(fmax(1.0, ceil(distance)));
      else
        edge_lengths[metric] = distance;
    }
    __syncwarp();
  }

  __device__ bool collides(const RrtSpace& space,
                           Scene scene,
                           uint32_t environment_id) const {
    const uint32_t lane = threadIdx.x % 32;
    const double reciprocal = 1.0 / double(segments);
    const uint64_t waves = (uint64_t(segments) + 32) / 32;
    for (uint64_t wave = 0; wave < waves; ++wave) {
      const uint64_t sample = wave * 32 + lane;
      const unsigned mask = __ballot_sync(0xffffffffu, sample <= segments);
      bool hit = false;
      if (sample <= segments) {
        const uint32_t controls[rrt_dimension] = {TPL_CONTROLS};
        Scalar full[rrt_fk_dof];
        for (uint32_t d = 0; d < rrt_fk_dof; ++d)
          full[d] = space.reference[d];
        const double ratio =
            shortcut_ratio(uint32_t(sample), segments, reciprocal);
        for (uint32_t d = 0; d < rrt_dimension; ++d) {
          full[controls[d]] =
              sample == 0 ? a.q[d]
              : sample == segments
                  ? b.q[d]
                  : Scalar(double(a.q[d]) + ratio * joint_delta[d]);
        }
        // The input path already validates spheres unaffected by the controls.
        hit = tenkai_collision_moving<true>(full, scene, environment_id, mask);
      }
      if (__any_sync(0xffffffffu, hit))
        return true;
    }
    return false;
  }

  __device__ uint32_t splice(Scalar* __restrict__ path,
                             uint32_t vertex_count) const {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t insert_a = a.left != a.right;
    const uint32_t insert_b = b.left != b.right;
    const uint32_t destination = a.left + 1 + insert_a + insert_b;
    const size_t tail_size = size_t(vertex_count - b.right) * rrt_dimension;
    const Scalar* tail = path + size_t(b.right) * rrt_dimension;
    Scalar* output = path + size_t(destination) * rrt_dimension;
    // Interior samples can insert a vertex, so the tail can move either way.
    if (destination != b.right) {
      for (size_t base = 0; base < tail_size; base += 32) {
        const size_t index =
            destination > b.right ? tail_size - 1 - base - lane : base + lane;
        Scalar value = 0;
        if (base + lane < tail_size)
          value = tail[index];
        // Overlapping destinations must not overwrite unread values.
        __syncwarp();
        if (base + lane < tail_size)
          output[index] = value;
        __syncwarp();
      }
    }
    for (uint32_t d = lane; d < rrt_dimension; d += 32) {
      if (insert_a)
        path[size_t(a.left + 1) * rrt_dimension + d] = a.q[d];
      if (insert_b)
        path[size_t(a.left + 1 + insert_a) * rrt_dimension + d] = b.q[d];
    }
    __syncwarp();
    return destination + vertex_count - b.right;
  }

  __device__ static void update_cumulative_distances(
      const Scalar* __restrict__ path,
      uint32_t first_vertex,
      uint32_t vertex_count,
      double* cumulative) {
    const uint32_t lane = threadIdx.x % 32;
    for (uint64_t base = first_vertex; base < vertex_count; base += 32) {
      const uint64_t i = base + lane;
      const uint64_t remaining = vertex_count - base;
      const uint32_t count = uint32_t(remaining < 32 ? remaining : 32);
      const double edge =
          i < vertex_count ? edge_length(path + size_t(i - 1) * rrt_dimension,
                                         path + size_t(i) * rrt_dimension)
                           : 0;
      double prefix = cumulative[base - 1];
      // Keep the serial sum order so later samples use the same arc lengths.
      for (uint32_t offset = 0; offset < count; ++offset) {
        const double value = __shfl_sync(0xffffffffu, edge, offset);
        if (lane >= offset)
          prefix += value;
      }
      if (i < vertex_count)
        cumulative[i] = prefix;
      __syncwarp();
    }
  }

  __device__ static double edge_length(const Scalar* a, const Scalar* b) {
    double squared = 0;
    for (uint32_t d = 0; d < rrt_dimension; ++d) {
      const double delta = double(b[d]) - double(a[d]);
      squared += delta * delta;
    }
    return sqrt(squared);
  }
};
}  // namespace tenkai_f32
#endif
