#include "rrt/bindings.cu"

struct ShortcutProblem {
  size_t offset;
  uint32_t length;
  uint32_t environment_id;
  uint64_t seed;
};

// One warp per path, as in the planner.
__global__ void shortcut_kernel(Scalar* paths, double* distances,
                                const ShortcutProblem* problems, model::RrtSpace space,
                                model::Scene scene, tenkai::ShortcutConfig config,
                                uint32_t* lengths) {
  __shared__ model::ShortcutState state;
  const ShortcutProblem problem = problems[blockIdx.x];
  const uint32_t length = state.shorten(
      paths + problem.offset * model::rrt_dimension, distances + problem.offset,
      problem.length, problem.environment_id, problem.seed, space, scene, config);
  if (threadIdx.x == 0) lengths[blockIdx.x] = length;
}

extern "C" int test_shortcut(void* handle,
                             const tenkai::ShortcutConfig* config,
                             uint32_t count,
                             const uint64_t* offsets,
                             Scalar* paths,
                             uint32_t* lengths,
                             const uint32_t* ids,
                             const uint64_t* seeds,
                             double resolution) {
  return boundary([&] {
    model::RrtSpace space{};
    for (uint32_t d = 0; d < model::rrt_dimension; ++d) {
      space.lower[d] = -1;
      space.upper[d] = 1;
      space.resolution[d] = Scalar(resolution);
    }
    std::vector<ShortcutProblem> problems(count);
    for (uint32_t p = 0; p < count; ++p) {
      problems[p] = {size_t(offsets[p]), lengths[p], ids[p], seeds[p]};
    }
    const size_t capacity = offsets[count];
    model::DeviceBuffer<Scalar> coordinates(capacity * model::rrt_dimension);
    model::DeviceBuffer<double> distances(capacity);
    model::DeviceBuffer<ShortcutProblem> descriptors(count);
    model::DeviceBuffer<uint32_t> output_lengths(count);
    coordinates.upload(paths, capacity * model::rrt_dimension);
    descriptors.upload(problems.data(), count);
    shortcut_kernel<<<count, 32>>>(
        coordinates.data(), distances.data(), descriptors.data(), space,
        context(handle).scene, *config, output_lengths.data());
    model::cuda_check(cudaGetLastError(), "test shortcut kernel");
    coordinates.download(paths, capacity * model::rrt_dimension);
    output_lengths.download(lengths, count);
  });
}

constexpr size_t metric_count = 4 + model::rrt_dimension;

__global__ void shortcut_metrics_kernel(const Scalar* points,
                                       const Scalar* resolution,
                                       model::RrtNorm norm,
                                       double* output) {
  __shared__ model::ShortcutState state;
  const uint32_t lane = threadIdx.x;
  const size_t id = blockIdx.x;
  const Scalar* path = points + id * 4 * model::rrt_dimension;
  model::RrtSpace space{};
  space.norm = norm;
  for (uint32_t d = 0; d < model::rrt_dimension; ++d)
    space.resolution[d] = resolution[id * model::rrt_dimension + d];
  if (lane == 0) {
    state.a.left = 0;
    state.a.right = 1;
    state.a.ratio = 0.25;
    state.b.left = 2;
    state.b.right = 3;
    state.b.ratio = 0.75;
  }
  __syncwarp();
  state.measure_candidate(path, space);
  output += metric_count * id;
  if (lane < 3) output[lane] = state.edge_lengths[lane];
  if (lane == 3) output[3] = state.segments;
  for (uint32_t d = lane; d < model::rrt_dimension; d += 32)
    output[4 + d] = state.joint_delta[d];
}

extern "C" int test_shortcut_metrics(uint32_t count,
                                    const Scalar* points,
                                    const Scalar* resolution,
                                    uint32_t norm,
                                    double* output) {
  return boundary([&] {
    const size_t coordinates = size_t(count) * model::rrt_dimension;
    model::DeviceBuffer<Scalar> device_points(4 * coordinates);
    model::DeviceBuffer<Scalar> device_resolution(coordinates);
    model::DeviceBuffer<double> device_output(metric_count * count);
    device_points.upload(points, 4 * coordinates);
    device_resolution.upload(resolution, coordinates);
    shortcut_metrics_kernel<<<count, 32>>>(device_points.data(), device_resolution.data(),
                                          model::RrtNorm(norm), device_output.data());
    model::cuda_check(cudaGetLastError(), "test shortcut metrics");
    device_output.download(output, metric_count * count);
  });
}

__global__ void shortcut_ratios_kernel(uint32_t count,
                                      const uint32_t* samples,
                                      const uint32_t* segments,
                                      double* output) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = model::shortcut_ratio(samples[i], segments[i], 1.0 / double(segments[i]));
}

extern "C" int test_shortcut_ratios(uint32_t count,
                                   const uint32_t* samples,
                                   const uint32_t* segments,
                                   double* output) {
  return boundary([&] {
    model::DeviceBuffer<uint32_t> device_samples(count);
    model::DeviceBuffer<uint32_t> device_segments(count);
    model::DeviceBuffer<double> device_output(count);
    device_samples.upload(samples, count);
    device_segments.upload(segments, count);
    shortcut_ratios_kernel<<<(count + 255) / 256, 256>>>(
        count, device_samples.data(), device_segments.data(), device_output.data());
    model::cuda_check(cudaGetLastError(), "test shortcut ratios");
    device_output.download(output, count);
  });
}
