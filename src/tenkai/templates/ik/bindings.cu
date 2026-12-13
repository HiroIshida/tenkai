#include <cuda_runtime.h>
#include "device_buffer.cuh"
#include "kernels.cuh"

namespace model = tenkai_f32;

/* TPL_LAYOUT_ASSERTS */

namespace {
template <typename T>
struct Input : model::DeviceBuffer<T> {
  Input(const T* host, size_t count) : model::DeviceBuffer<T>(count) {
    this->upload(host, count);
  }
};
}  // namespace

extern "C" const char* ik_solve(uint32_t batch,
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
                                const model::Environment* environments,
                                size_t environment_count,
                                const model::Box* boxes,
                                size_t box_count,
                                const model::Sphere* spheres,
                                size_t sphere_count,
                                const model::Cylinder* cylinders,
                                size_t cylinder_count,
                                const model::Ground* grounds,
                                float* output,
                                uint32_t* counts) {
  try {
    const size_t count = size_t(batch) * seeds;
    const size_t result_size = size_t(batch) * limit * ik::n;
    Input<float> goals(targets, size_t(batch) * 7);
    Input<float> starts(initial, (stride ? count : seeds) * ik::n);
    model::DeviceBuffer<float> candidates(count * ik::n);
    model::DeviceBuffer<float> scores(count), results(result_size);
    model::DeviceBuffer<uint32_t> lengths(batch);
    Input<uint32_t> ids(environment_ids, batch);
    Input<model::Environment> env(environments, environment_count);
    Input<model::Box> box(boxes, box_count);
    Input<model::Sphere> sphere(spheres, sphere_count);
    Input<model::Cylinder> cylinder(cylinders, cylinder_count);
    Input<model::Ground> ground(grounds,
                                model::has_ground ? environment_count : 0);
    model::Scene scene{env.data(), box.data(), sphere.data(), cylinder.data(),
                       ground.data()};

    const unsigned blocks = unsigned((count + 127) / 128);
    ik::iterate<<<blocks, 128>>>(goals.data(), starts.data(), candidates.data(),
                                 scores.data(), count, seeds, stride,
                                 iterations, position2, rotation2);
    model::cuda_check(cudaGetLastError(), "iterate IK");
    ik::reject_collisions<<<blocks, 128>>>(candidates.data(), scores.data(),
                                           count, seeds, scene, ids.data());
    model::cuda_check(cudaGetLastError(), "check IK collisions");
    ik::select<<<batch, 32>>>(candidates.data(), scores.data(), seeds, limit,
                              separation2, results.data(), lengths.data());
    model::cuda_check(cudaGetLastError(), "select IK solutions");
    results.download(output, result_size);
    lengths.download(counts, batch);
    return nullptr;
  } catch (const std::exception& error) {
    static thread_local std::string message;
    message = error.what();
    return message.c_str();
  }
}
