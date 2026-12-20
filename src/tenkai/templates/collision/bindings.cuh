#ifndef TENKAI_COLLISION_BINDINGS_INCLUDED
#define TENKAI_COLLISION_BINDINGS_INCLUDED
#include <vector>

#include "../scene.cuh"

using Scalar = model::Scalar;

// Keep the configuration batch compact when every scene shares the same motion.
__global__ void collision_grid(const Scalar* configurations,
                               model::Scene scene,
                               uint32_t count,
                               size_t total,
                               unsigned char* flags) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) {
    flags[i] = tenkai_collision_one(configurations + (i % count) * TPL_FK_DOF,
                                    scene, i / count);
  }
}

extern "C" int collision_check(const DeviceScene* ctx,
                               const double* configurations,
                               const uint32_t* environment_ids,
                               uint32_t count,
                               unsigned char* output) {
  return boundary([&] {
    if (!ctx)
      throw std::invalid_argument("null collision handle");
    if (!count) {
      return;
    }
    if (!configurations || !output) {
      throw std::invalid_argument("null collision input/output");
    }

    std::vector<Scalar> q(size_t(count) * TPL_FK_DOF);
    for (size_t i = 0; i < q.size(); ++i) {
      q[i] = Scalar(configurations[i]);
    }

    const size_t total =
        environment_ids ? count : size_t(count) * ctx->environment_count;
    model::DeviceBuffer<Scalar> device_q(q.size());
    model::DeviceBuffer<uint32_t> ids(environment_ids ? count : 0);
    model::DeviceBuffer<unsigned char> flags(total);
    device_q.upload(q.data(), q.size());
    const size_t blocks = (total + 127) / 128;
    if (environment_ids) {
      ids.upload(environment_ids, count);
      tenkai_collision<<<blocks, 128>>>(device_q.data(), ids.data(), ctx->scene,
                                        flags.data(), count);
    } else {
      collision_grid<<<blocks, 128>>>(device_q.data(), ctx->scene, count, total,
                                      flags.data());
    }
    model::cuda_check(cudaGetLastError(), "launch collision check");

    flags.download(output, total);
  });
}
#endif
