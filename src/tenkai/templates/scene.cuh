#ifndef TENKAI_SCENE_INCLUDED
#define TENKAI_SCENE_INCLUDED
#include <cstdint>
#include <stdexcept>
#include <string>

#include "TPL_MODEL_HEADER"
#include "device_buffer.cuh"

namespace model = tenkai_f32;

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
}  // namespace

namespace tenkai_f32 {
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
}  // namespace tenkai_f32

using tenkai_f32::DeviceScene;
using tenkai_f32::HostScene;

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

#endif
