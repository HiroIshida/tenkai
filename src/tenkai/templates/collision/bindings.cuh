#ifndef TENKAI_COLLISION_BINDINGS_INCLUDED
#define TENKAI_COLLISION_BINDINGS_INCLUDED
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "../TPL_MODEL_HEADER"
#include "../device_buffer.cuh"

namespace model = tenkai_f32;
using Scalar = model::Scalar;

namespace {
thread_local std::string last_error;

template <typename F>
int boundary(F operation) {
  try {
    operation();
    last_error.clear();
    return 0;
  } catch (const std::exception& error) {
    last_error = error.what();
    return -1;
  }
}

template <typename T>
struct HostArray {
  const T* data;
  size_t count;
};

struct HostScene {
  HostArray<model::Environment> environments;
  HostArray<model::Box> boxes;
  HostArray<model::Sphere> spheres;
  HostArray<model::Cylinder> cylinders;
  const model::Ground* grounds;
};

struct DeviceScene {
  uint32_t environment_count;

  model::DeviceBuffer<model::Environment> environments;
  model::DeviceBuffer<model::Box> boxes;
  model::DeviceBuffer<model::Sphere> spheres;
  model::DeviceBuffer<model::Cylinder> cylinders;
  model::DeviceBuffer<model::Ground> grounds;
  model::Scene scene;

  explicit DeviceScene(const HostScene& host)
      : environment_count(host.environments.count),
        environments(host.environments.count),
        boxes(host.boxes.count),
        spheres(host.spheres.count),
        cylinders(host.cylinders.count),
        grounds(model::has_ground ? environment_count : 0) {
    environments.upload(host.environments.data, host.environments.count);
    boxes.upload(host.boxes.data, host.boxes.count);
    spheres.upload(host.spheres.data, host.spheres.count);
    cylinders.upload(host.cylinders.data, host.cylinders.count);
    grounds.upload(host.grounds, model::has_ground ? environment_count : 0);
    scene = {environments.data(), boxes.data(), spheres.data(),
             cylinders.data(), grounds.data()};
  }
};
}  // namespace

extern "C" const char* collision_error() {
  return last_error.c_str();
}

extern "C" int collision_create_scene(uint32_t environment_count,
                                      const model::Environment* environments,
                                      const model::Box* boxes,
                                      uint32_t box_count,
                                      const model::Sphere* spheres,
                                      uint32_t sphere_count,
                                      const model::Cylinder* cylinders,
                                      uint32_t cylinder_count,
                                      const model::Ground* grounds,
                                      void** output) {
  return boundary([&] {
    if (!output || !environment_count)
      throw std::invalid_argument("invalid collision scene");
    *output = new DeviceScene({{environments, environment_count},
                               {boxes, box_count},
                               {spheres, sphere_count},
                               {cylinders, cylinder_count},
                               grounds});
  });
}

extern "C" void collision_destroy(void* handle) {
  delete static_cast<DeviceScene*>(handle);
}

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
