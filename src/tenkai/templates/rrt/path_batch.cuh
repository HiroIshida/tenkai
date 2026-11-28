#ifndef tenkai_f32_PATH_BATCH_INCLUDED
#define tenkai_f32_PATH_BATCH_INCLUDED
#include <cuda_runtime.h>

#include <vector>

#include "device_buffer.cuh"
#include "shortcut.cuh"

namespace tenkai_f32 {
// Paths are packed in completion order; each problem records its offset.
struct PathOutput {
  Scalar* coordinates;
  double* distances;  // Null disables shortcutting.
  unsigned long long* offsets;
  unsigned long long* used;
  unsigned long long capacity;
};

// The warp that found a path copies it out, shortening it first when enabled,
// and returns its final length. A path that does not fit is dropped; the host
// sees `used` exceed the capacity and solves again with a larger output.
// Shortcut=false compiles the shortcutting out of kernels that never use it.
template <bool Shortcut>
__device__ inline uint32_t emit_path(PathOutput output,
                                     size_t id,
                                     const RrtProblem& problem,
                                     const Scalar* nodes,
                                     const uint32_t* indices,
                                     uint32_t length,
                                     const RrtSpace& space,
                                     Scene scene,
                                     const tenkai::ShortcutConfig& shortcut,
                                     ShortcutState& state) {
  const uint32_t lane = threadIdx.x % 32;
  const bool shorten = Shortcut && output.distances && length >= 3;
  // A shortcut can insert one vertex per step.
  const unsigned long long steps = !shorten ? 0
                                   : shortcut.max_steps == UINT32_MAX
                                       ? length
                                       : shortcut.max_steps;
  unsigned long long offset = 0;
  if (lane == 0) {
    offset = atomicAdd(output.used, length + steps);
    output.offsets[id] = offset;
  }
  offset = __shfl_sync(0xffffffffu, offset, 0);
  if (offset + length + steps > output.capacity) {
    return length;
  }

  Scalar* path = output.coordinates + offset * rrt_dimension;
  for (size_t i = lane; i < size_t(length) * rrt_dimension; i += 32) {
    path[i] = nodes[size_t(indices[i / rrt_dimension]) * rrt_dimension +
                    i % rrt_dimension];
  }
  __syncwarp();
  if (!shorten) {
    return length;
  }
  return shortcut_path(path, output.distances + offset, length,
                       problem.environment_id, problem.seed, space, scene,
                       shortcut, state);
}

class PathBatch {
 public:
  PathBatch(size_t problems, uint32_t max_nodes)
      : max_nodes_(max_nodes),
        offsets_(problems),
        host_offsets_(problems),
        lengths_(problems) {}

  PathOutput output(const tenkai::ShortcutConfig* shortcut) {
    const bool shorten =
        shortcut && shortcut->max_steps && shortcut->max_empty_steps;
    // Shortcutting indexes a path and its inserted vertices with uint32_t.
    if (shorten && shortcut->max_steps != UINT32_MAX &&
        shortcut->max_steps > UINT32_MAX - max_nodes_) {
      throw std::length_error("shortcut path capacity overflow");
    }
    if (!capacity_) {
      reserve(storage_product(lengths_.size(), initial_vertices));
    }
    if (shorten) {
      distances_.reserve(capacity_);
    }
    cuda_check(cudaMemset(used_.data(), 0, sizeof(unsigned long long)),
               "reset RRT path output");
    return {coordinates_.data(), shorten ? distances_.data() : nullptr,
            offsets_.data(), used_.data(), capacity_};
  }

  // Returns false, after growing the output, when some path did not fit.
  bool finish(const std::vector<tenkai::RrtResult>& results) {
    unsigned long long used;
    used_.download(&used, 1);
    if (used > capacity_) {
      reserve(used + used / 4);
      return false;
    }

    // One copy of the packed paths serves every later path() call.
    offsets_.download(host_offsets_.data(), host_offsets_.size());
    host_coordinates_.resize(storage_product(used, rrt_dimension));
    coordinates_.download(host_coordinates_.data(), host_coordinates_.size());
    vertices_ = 0;
    for (size_t p = 0; p < results.size(); ++p) {
      lengths_[p] = results[p].path_length;
      vertices_ += lengths_[p];
    }
    return true;
  }

  std::vector<Scalar> path(size_t problem) const {
    const auto begin =
        host_coordinates_.begin() + host_offsets_.at(problem) * rrt_dimension;
    return {begin, begin + size_t(lengths_[problem]) * rrt_dimension};
  }

  size_t length() const { return vertices_; }

  std::vector<Scalar> paths() const {
    std::vector<Scalar> result;
    result.reserve(storage_product(vertices_, rrt_dimension));
    for (size_t p = 0; p < lengths_.size(); ++p) {
      const auto begin =
          host_coordinates_.begin() + host_offsets_[p] * rrt_dimension;
      result.insert(result.end(), begin,
                    begin + size_t(lengths_[p]) * rrt_dimension);
    }
    return result;
  }

 private:
  // A first guess for typical paths; a larger batch grows the output once.
  static constexpr size_t initial_vertices = 64;

  void reserve(size_t vertices) {
    coordinates_.reserve(storage_product(vertices, rrt_dimension));
    capacity_ = vertices;
  }

  uint32_t max_nodes_;
  size_t capacity_ = 0;
  size_t vertices_ = 0;
  DeviceBuffer<Scalar> coordinates_;
  DeviceBuffer<double> distances_;
  DeviceBuffer<unsigned long long> offsets_;
  DeviceBuffer<unsigned long long> used_{1};
  std::vector<unsigned long long> host_offsets_;
  std::vector<Scalar> host_coordinates_;
  std::vector<uint32_t> lengths_;
};
}  // namespace tenkai_f32
#endif
