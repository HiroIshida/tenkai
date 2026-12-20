#include "scene.cuh"

/* TPL_LAYOUT_ASSERTS */

namespace {
template <typename T>
struct Input : model::DeviceBuffer<T> {
  Input(const T* host, size_t count) : model::DeviceBuffer<T>(count) {
    this->upload(host, count);
  }
};
}  // namespace

extern "C" int ik_solve(const DeviceScene* ctx,
                        uint32_t batch,
                        uint32_t seeds,
                        uint32_t stride,
                        uint32_t iterations,
                        uint32_t limit,
                        float position2,
                        float rotation2,
                        float separation2,
                        const float* targets,
                        const float* initial,
                        const uint32_t* environment_ids,
                        float* output,
                        uint32_t* counts) {
  return boundary([&] {
    const size_t count = size_t(batch) * seeds;
    const size_t result_size = size_t(batch) * limit * ik::n;
    Input<float> goals(targets, size_t(batch) * 7);
    Input<float> starts(initial, (stride ? count : seeds) * ik::n);
    model::DeviceBuffer<float> candidates(count * ik::n);
    model::DeviceBuffer<float> scores(count), results(result_size);
    model::DeviceBuffer<uint32_t> lengths(batch);
    Input<uint32_t> ids(environment_ids, batch);

    const unsigned blocks = unsigned((count + 127) / 128);
    ik::iterate<<<blocks, 128>>>(goals.data(), starts.data(), candidates.data(),
                                 scores.data(), count, seeds, stride,
                                 iterations, position2, rotation2);
    model::cuda_check(cudaGetLastError(), "iterate IK");
    ik::reject_collisions<<<blocks, 128>>>(
        candidates.data(), scores.data(), count, seeds, ctx->scene, ids.data());
    model::cuda_check(cudaGetLastError(), "check IK collisions");
    ik::select<<<batch, 32>>>(candidates.data(), scores.data(), seeds, limit,
                              separation2, results.data(), lengths.data());
    model::cuda_check(cudaGetLastError(), "select IK solutions");
    results.download(output, result_size);
    lengths.download(counts, batch);
  });
}
