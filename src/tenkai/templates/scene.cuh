#ifndef TENKAI_SCENE_INCLUDED
#define TENKAI_SCENE_INCLUDED
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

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

#if defined(TENKAI_INDEXED_SCENE) && TPL_INDEX_OBJECTS
struct GridRow {
  Range objects;
  uint32_t environment;
  bool different_ground;
};

inline Sphere enclosing_object(const Pose& pose, double radius) {
  const float* r = pose.world_to_local;
  for (int i = 0; i < 3; ++i) {
    double error = 0;
    for (int j = 0; j < 3; ++j) {
      double dot = 0;
      for (int k = 0; k < 3; ++k)
        dot += double(r[3 * k + i]) * r[3 * k + j];
      error += fabs(dot - double(i == j));
    }
    // A lower bound on the eigenvalues of R^T R also covers native callers
    // whose transform does not meet the Python rotation contract.
    if (!(error <= 0x1p-10))
      return {pose.position, INFINITY};
  }
  return {pose.position, nextafterf(float(radius), INFINITY)};
}

inline bool upright(const Pose& pose) {
  const float* r = pose.world_to_local;
  return r[2] == 0 && r[5] == 0 && r[6] == 0 && r[7] == 0 && fabsf(r[8]) == 1;
}

struct DiskExtent {
  double radius, half_height;
};

inline DiskExtent tilted_extent(const Box& box) {
  const float* r = box.pose.world_to_local;
  const double a = .5 * box.extents.x, b = .5 * box.extents.y,
               c = .5 * box.extents.z;
  double radius = 0;
  // Opposite corners have the same horizontal radius.
  for (int j : {-1, 1})
    for (int k : {-1, 1})
      radius = std::max(radius, hypot(a * r[0] + j * b * r[3] + k * c * r[6],
                                      a * r[1] + j * b * r[4] + k * c * r[7]));
  return {radius, a * fabs(r[2]) + b * fabs(r[5]) + c * fabs(r[8])};
}

inline DiskExtent tilted_extent(const Cylinder& cylinder) {
  const float* r = cylinder.pose.world_to_local;
  const double a = cylinder.radius, h = .5 * cylinder.height;
  return {a + h * hypot(r[6], r[7]), a * hypot(r[2], r[5]) + h * fabs(r[8])};
}

template <class Shape>
inline BroadObject projected_object(const Shape& shape,
                                    DiskExtent extent,
                                    uint32_t index,
                                    unsigned type) {
  if (!upright(shape.pose)) {
    const double outer = hypot(extent.radius, extent.half_height);
    const DiskExtent tilted = tilted_extent(shape);
    // For accepted rotations ||R^-1 - R^T|| is below 2^-9, including rounding.
    extent = {std::min(outer, tilted.radius) + 0x1p-9 * outer,
              std::min(outer, tilted.half_height) + 0x1p-9 * outer};
  }
  return {enclosing_object(shape.pose, extent.radius), index, type,
          nextafterf(float(extent.half_height), INFINITY), 0};
}

inline float projected_lower(const BroadObject& item,
                             const Box* boxes,
                             float nx,
                             float ny) {
  const Vec3 p = item.bound.position;
  double support = item.bound.radius * (1. + 0x1p-9);
  if (item.type == BoxType) {
    const Box& box = boxes[item.index];
    const float* r = box.pose.world_to_local;
    const double x = nx, y = ny;
    support = .5 * (fabs(x * r[0] + y * r[1]) * box.extents.x +
                    fabs(x * r[3] + y * r[4]) * box.extents.y +
                    fabs(x * r[6] + y * r[7]) * box.extents.z);
    support += 0x1p-9 * (item.bound.radius + item.half_height);
  }
  const double error = 0x1p-15 * (1. + fabs(p.x) + fabs(p.y) +
                                  item.bound.radius + item.half_height);
  return float(double(nx) * p.x + double(ny) * p.y - support - error);
}

inline ObstacleRange order_obstacles(std::vector<BroadObject>& objects,
                                     size_t begin,
                                     const Box* boxes) {
  static const auto directions = [] {
    std::array<std::array<float, 2>, 32> normals;
    const double angle = 2. * acos(-1.) / normals.size();
    for (size_t i = 0; i < normals.size(); ++i)
      normals[i] = {float(cos(i * angle)), float(sin(i * angle))};
    return normals;
  }();
  ObstacleRange range{begin, 1, 0, -INFINITY};
  const auto first = objects.begin() + begin;
  for (const auto& n : directions) {
    float lower = INFINITY;
    for (auto i = first; i != objects.end(); ++i)
      lower = std::min(lower, projected_lower(*i, boxes, n[0], n[1]));
    // The base is at the origin. Prefer the largest empty half-space around it.
    if (lower > range.lower)
      range = {begin, n[0], n[1], lower};
  }
  for (auto i = first; i != objects.end(); ++i)
    i->lower = projected_lower(*i, boxes, range.nx, range.ny);
  std::sort(first, objects.end(),
            [](const BroadObject& a, const BroadObject& b) {
              return a.lower < b.lower;
            });
  return range;
}
#endif

#if TPL_INDEX_OBJECTS
struct CollisionWorkspace {
  DeviceBuffer<float> configurations;
  DeviceBuffer<uint32_t> ids;
  DeviceBuffer<unsigned char> flags;
#ifdef TENKAI_INDEXED_SCENE
  DeviceBuffer<unsigned char> poses;
#endif
};
#endif

struct DeviceScene {
  uint32_t environment_count;
#if TPL_INDEX_OBJECTS
  mutable std::mutex workspace_mutex;
  mutable CollisionWorkspace workspace;
#endif
#if defined(TENKAI_INDEXED_SCENE) && TPL_INDEX_OBJECTS
  float sphere_scale = 0;
  bool varying_ground = false;
  DeviceBuffer<BroadObject> broad_objects;
  DeviceBuffer<GridRow> grid_rows;
  DeviceBuffer<SphereKey> grid_obstacles;
  DeviceBuffer<ObstacleRange> broad_ranges;
#endif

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
#if defined(TENKAI_INDEXED_SCENE) && TPL_INDEX_OBJECTS
#ifdef __HIPCC__
    int device;
    hipDeviceProp_t properties;
    cuda_check(hipGetDevice(&device), "collision device");
    cuda_check(hipGetDeviceProperties(&properties, device),
               "collision architecture");
    if (strncmp(properties.gcnArchName, "gfx1201", 7) != 0 ||
        (properties.gcnArchName[7] && properties.gcnArchName[7] != ':'))
      return;
#endif
    index_objects(host);
#endif
  }

#if defined(TENKAI_INDEXED_SCENE) && TPL_INDEX_OBJECTS
 private:
  void index_objects(const HostScene& host) {
    float extent = 0;
    auto measure = [&extent](Sphere s) {
      const float size = fmaxf(
          s.radius, fmaxf(fabsf(s.position.x),
                          fmaxf(fabsf(s.position.y), fabsf(s.position.z))));
      if (std::isfinite(size))
        extent = fmaxf(extent, size);
    };
    for (size_t i = 0; i < host.spheres.count; ++i)
      measure(host.spheres.data[i]);
    std::vector<BroadObject> objects;
    std::vector<ObstacleRange> ranges;
    if (host.boxes.count || host.cylinders.count) {
      ranges.reserve(environment_count);
      objects.reserve(host.boxes.count + host.spheres.count +
                      host.cylinders.count);
      for (size_t i = 0; i < environment_count; ++i) {
        const Environment& env = host.environments.data[i];
        const size_t begin = objects.size();
        for (size_t j = 0; j < env.boxes.count; ++j) {
          const size_t k = env.boxes.offset + j;
          const Box& box = host.boxes.data[k];
          const Vec3 e = box.extents;
          objects.push_back(projected_object(
              box, {0.5 * hypot(double(e.x), double(e.y)), 0.5 * e.z},
              uint32_t(k), BoxType));
          measure(objects.back().bound);
        }
        for (size_t j = 0; j < env.spheres.count; ++j) {
          const size_t k = env.spheres.offset + j;
          const Sphere sphere = host.spheres.data[k];
          objects.push_back(
              {sphere, uint32_t(k), SphereType, sphere.radius, 0});
        }
        for (size_t j = 0; j < env.cylinders.count; ++j) {
          const size_t k = env.cylinders.offset + j;
          const Cylinder& cylinder = host.cylinders.data[k];
          objects.push_back(projected_object(
              cylinder, {cylinder.radius, 0.5 * cylinder.height}, uint32_t(k),
              CylinderType));
          measure(objects.back().bound);
        }
        for (size_t k = begin; k < objects.size(); ++k) {
          BroadObject& item = objects[k];
          const Vec3 p = item.bound.position;
          // Outside this range FP32 squared distances can saturate in the exact
          // predicate.
          if (!(fabsf(p.x) < 0x1p60f && fabsf(p.y) < 0x1p60f &&
                fabsf(p.z) < 0x1p60f && item.bound.radius >= 0.f &&
                item.bound.radius < 0x1p60f && item.half_height >= 0.f &&
                item.half_height < 0x1p60f))
            return;
          item.half_height = item.half_height * (1.f + 0x1p-9f) + 0x1p-60f;
          extent = fmaxf(extent, item.half_height);
        }
        ranges.push_back(order_obstacles(objects, begin, host.boxes.data));
      }
      broad_objects.reserve(objects.size());
      broad_objects.upload(objects.data(), objects.size());
      broad_ranges.reserve(ranges.size());
      broad_ranges.upload(ranges.data(), ranges.size());
      scene.broad_objects = broad_objects.data();
      scene.broad_ranges = broad_ranges.data();
    }
    int exponent = 0;
    frexpf(extent, &exponent);
    // Keep squared distances at the edge of the integer lattice in normal FP32
    // range.
    sphere_scale =
        ldexpf(1.f, int(fmaxf(-48.f, fminf(48.f, lattice_digits - exponent))));
    if (environment_count >= 16)
      pack_grid(host, objects, ranges);
  }

  void pack_grid(const HostScene& host,
                 const std::vector<BroadObject>& objects,
                 const std::vector<ObstacleRange>& ranges) {
    std::vector<GridRow> rows;
    rows.reserve(environment_count);
    for (uint32_t i = 0; i < environment_count; ++i) {
      const Environment& env = host.environments.data[i];
      Range range = env.spheres;
      if (!objects.empty()) {
        range.offset = ranges[i].offset;
        range.count += env.boxes.count + env.cylinders.count;
      }
      const bool different =
          has_ground && host.grounds[i].height != host.grounds[0].height;
      if (different) {
        varying_ground = true;
        range.count = 0;
      }
      rows.push_back({range, i, different});
    }
    // A WMMA tile runs to the longest row. Break ties by the first shape
    // to reduce divergence in the subsequent contact tests.
    std::stable_sort(rows.begin(), rows.end(),
                     [&](const GridRow& a, const GridRow& b) {
                       if (a.objects.count != b.objects.count)
                         return a.objects.count > b.objects.count;
                       return !objects.empty() && a.objects.count &&
                              objects[a.objects.offset].type <
                                  objects[b.objects.offset].type;
                     });
    grid_rows.reserve(rows.size());
    grid_rows.upload(rows.data(), rows.size());

    std::vector<SphereKey> keys;
    const size_t count = objects.empty() ? host.spheres.count : objects.size();
    keys.reserve(count);
    for (size_t i = 0; i < count; ++i)
      keys.push_back(
          objects.empty()
              ? sphere_key<false>(host.spheres.data[i], 0.f, sphere_scale)
              : sphere_key<true>(objects[i].bound, objects[i].half_height,
                                 sphere_scale));
    grid_obstacles.reserve(keys.size());
    grid_obstacles.upload(keys.data(), keys.size());
  }
#endif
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
