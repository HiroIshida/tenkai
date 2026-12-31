#ifndef tenkai_f32_SDF_INCLUDED
#define tenkai_f32_SDF_INCLUDED
#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_runtime.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Host scene packing and device code must agree on the layout. Each build
// targets a single virtual architecture, including PTX for newer GPUs.
#if defined(__HIPCC__) || \
    (defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 750)
#define TENKAI_INDEXED_SCENE
#endif

namespace tenkai_f32 {
using Scalar = float;
constexpr bool has_ground = TPL_HAS_GROUND;

struct Vec3 {
  Scalar x, y, z;
};

struct Pose {
  Vec3 position;
  Scalar world_to_local[9];  // Row-major inverse rigid rotation.
};

struct Box {
  Pose pose;
  Vec3 extents;
};  // Full side lengths.

struct Sphere {
  Vec3 position;
  Scalar radius;
};

struct Cylinder {
  Pose pose;
  Scalar radius;
  Scalar height;
};  // Local Z axis, full height.

struct Ground {
  Scalar height;
};  // Surface z = -height; negative side is occupied.

struct Range {
  size_t offset;
  size_t count;
};

enum GeometryType : unsigned {
  BoxType = 1,
  SphereType = 2,
  CylinderType = 4,
  AllTypes = BoxType | SphereType | CylinderType
};

struct Environment {
  Range boxes;
  Range spheres;
  Range cylinders;
};

#ifdef TENKAI_INDEXED_SCENE
struct BroadObject {
  Sphere bound;
  uint32_t index;
  unsigned type;
  float half_height;
  float lower;
};

struct ObstacleRange {
  size_t offset;
  float nx, ny, lower;
};
#endif

struct Scene {
  const Environment* environments;
  const Box* boxes;
  const Sphere* spheres;
  const Cylinder* cylinders;
  const Ground* grounds;
#ifdef TENKAI_INDEXED_SCENE
  const BroadObject* broad_objects = nullptr;
  const ObstacleRange* broad_ranges = nullptr;
#endif
};

__device__ inline Vec3 local_point(const Pose& pose, Vec3 point) {
  const Scalar x = point.x - pose.position.x;
  const Scalar y = point.y - pose.position.y;
  const Scalar z = point.z - pose.position.z;

  const Scalar* r = pose.world_to_local;
  return {r[0] * x + r[1] * y + r[2] * z, r[3] * x + r[4] * y + r[5] * z,
          r[6] * x + r[7] * y + r[8] * z};
}

__device__ inline Vec3 box_face_distances(const Box& box, Vec3 point) {
  const Vec3 p = local_point(box.pose, point);
  return {fabsf(p.x) - box.extents.x * Scalar(0.5),
          fabsf(p.y) - box.extents.y * Scalar(0.5),
          fabsf(p.z) - box.extents.z * Scalar(0.5)};
}

__device__ inline Scalar squared_outside_distance(Vec3 face_distances) {
  const Scalar x = fmaxf(face_distances.x, Scalar(0));
  const Scalar y = fmaxf(face_distances.y, Scalar(0));
  const Scalar z = fmaxf(face_distances.z, Scalar(0));

  return x * x + y * y + z * z;
}

__device__ inline Scalar squared_distance(Vec3 a, Vec3 b) {
  const Scalar x = a.x - b.x;
  const Scalar y = a.y - b.y;
  const Scalar z = a.z - b.z;

  return x * x + y * y + z * z;
}

__device__ inline Scalar distance(const Box& box, Vec3 point) {
  const Vec3 d = box_face_distances(box, point);
  return sqrtf(squared_outside_distance(d)) +
         fminf(fmaxf(d.x, fmaxf(d.y, d.z)), Scalar(0));
}

__device__ inline Scalar distance(const Sphere& sphere, Vec3 point) {
  return sqrtf(squared_distance(point, sphere.position)) - sphere.radius;
}

__device__ inline Scalar distance(const Cylinder& cylinder, Vec3 point) {
  const Vec3 p = local_point(cylinder.pose, point);
  const Scalar radial = sqrtf(p.x * p.x + p.y * p.y) - cylinder.radius;
  const Scalar axial = fabsf(p.z) - cylinder.height * Scalar(0.5);
  const Scalar r = fmaxf(radial, Scalar(0));
  const Scalar z = fmaxf(axial, Scalar(0));

  return sqrtf(r * r + z * z) + fminf(fmaxf(radial, axial), Scalar(0));
}

__device__ inline Scalar distance(const Ground& ground, Vec3 point) {
  return point.z + ground.height;
}

__device__ inline Scalar squared_outside_distance(const Box& box, Vec3 point) {
  return squared_outside_distance(box_face_distances(box, point));
}

__device__ inline bool intersects(const Box& box, Vec3 point, Scalar radius) {
  return squared_outside_distance(box, point) <= radius * radius;
}

__device__ inline Scalar squared_sum_of_radii(Scalar first_radius,
                                              Scalar second_radius) {
  const Scalar sum = first_radius + second_radius;
  return sum * sum;
}

__device__ inline bool intersects(const Sphere& sphere,
                                  Vec3 point,
                                  Scalar radius) {
  const Scalar squared_radius = squared_sum_of_radii(sphere.radius, radius);
  return squared_distance(point, sphere.position) <= squared_radius;
}

__device__ inline uint32_t float_encoding(float value) {
  uint32_t encoding;
  memcpy(&encoding, &value, sizeof(value));
  return encoding;
}

__device__ inline float encoded_float(uint32_t encoding) {
  float value;
  memcpy(&value, &encoding, sizeof(value));
  return value;
}

__device__ inline Scalar squared_sqrt_limit(Scalar radius) {
  // Squaring radius alone changes the rounded sqrt comparison at tangency.
  const float next = encoded_float(float_encoding(radius) + 1);
  const double midpoint = (double(radius) + double(next)) * 0.5;
  const double square = midpoint * midpoint;
  float limit = float(square);
  if (double(limit) > square ||
      (double(limit) == square && (float_encoding(radius) & 1)))
    limit = encoded_float(float_encoding(limit) - 1);
  return limit;
}

__device__ inline Scalar squared_outside_distance(const Cylinder& cylinder,
                                                  Vec3 point) {
  const Vec3 p = local_point(cylinder.pose, point);
  const Scalar axial = fabsf(p.z) - cylinder.height * Scalar(0.5);
  const Scalar z = fmaxf(axial, Scalar(0));
  const Scalar radial = sqrtf(p.x * p.x + p.y * p.y) - cylinder.radius;
  const Scalar r = fmaxf(radial, Scalar(0));
  return r * r + z * z;
}

__device__ inline bool intersects(const Cylinder& cylinder,
                                  Vec3 point,
                                  Scalar radius) {
  return squared_outside_distance(cylinder, point) <=
         squared_sqrt_limit(radius);
}

__device__ inline bool intersects(const Ground& ground,
                                  Vec3 point,
                                  Scalar radius) {
  return distance(ground, point) <= radius;
}

__device__ inline Scalar distance(const Scene& scene,
                                  size_t environment_id,
                                  Vec3 point) {
  const Environment& env = scene.environments[environment_id];
  Scalar result = INFINITY;

  // Keep reductions unconditional; short-circuit tests would skip remaining
  // obstacles.
  for (size_t i = 0; i < env.boxes.count; ++i) {
    result = fminf(result, distance(scene.boxes[env.boxes.offset + i], point));
  }

  for (size_t i = 0; i < env.spheres.count; ++i) {
    result =
        fminf(result, distance(scene.spheres[env.spheres.offset + i], point));
  }

  for (size_t i = 0; i < env.cylinders.count; ++i) {
    result = fminf(result,
                   distance(scene.cylinders[env.cylinders.offset + i], point));
  }

  if (has_ground) {
    result = fminf(result, distance(scene.grounds[environment_id], point));
  }

  return result;
}

}  // namespace tenkai_f32
#endif
