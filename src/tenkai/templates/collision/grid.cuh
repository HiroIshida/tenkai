#ifndef TENKAI_COLLISION_GRID_INCLUDED
#define TENKAI_COLLISION_GRID_INCLUDED

#if defined(__HIPCC__) && TPL_LINK_COUNT > 0 && TPL_LINK_COUNT <= 32
#define TENKAI_HAS_COLLISION_GRID 1
#include <algorithm>

#include "../scene.cuh"

namespace tenkai_grid {
using namespace tenkai_f32;
constexpr unsigned link_count = TPL_LINK_COUNT;
struct Group {
  unsigned begin, end;
  float radius;
};
__device__ static const Group groups[link_count] = {TPL_GROUPS};
__device__ static const float radii[TPL_SPHERE_COUNT] = {TPL_RADII};

enum Decision : unsigned char { Clear, Hit, Recheck };

struct alignas(16) Robot {
  Center members[TPL_SPHERE_COUNT], bounds[link_count];
  SphereKey keys[link_count];
  bool base_hit;
};

__device__ static const Environment empty_environment{};
template <bool Projected>
__global__ void prepare(const float* configurations,
                        unsigned count,
                        Scene scene,
                        float scale,
                        Robot* poses) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float* q =
      TPL_FK_DOF ? configurations + size_t(i) * TPL_FK_DOF : configurations;
  Robot& pose = poses[i];
  const Scene base{&empty_environment, nullptr, nullptr, nullptr,
                   scene.grounds};
  pose.base_hit = tenkai_collision_one(q, base, 0);
  if (pose.base_hit)
    return;
  /* TPL_CENTERS */
  for (unsigned l = 0; l < link_count; ++l) {
    const Sphere ball = envelope(pose.bounds[l], groups[l].radius);
    SphereKey key = sphere_key<Projected>(ball, ball.radius, scale);
    if (Projected)
      key.interval = (key.interval << 16) | (key.interval >> 16);
    pose.keys[l] = key;
  }
}

#if defined(__gfx1201__)
template <bool Projected>
__device__ inline Range objects(Scene scene, size_t id) {
  const Environment env = scene.environments[id];
  return Projected
             ? Range{scene.broad_ranges[id].offset,
                     env.boxes.count + env.spheres.count + env.cylinders.count}
             : env.spheres;
}

__device__ inline Decision compare_distance(float squared,
                                            float radius,
                                            float error) {
  const float outer = radius + error, inner = radius - error;
  if (!(isfinite(squared) && isfinite(outer * outer)))
    return Recheck;
  if (squared > outer * outer)
    return Clear;
  if (inner > 0.f && squared < inner * inner)
    return Hit;
  return Recheck;
}

__device__ inline Decision contact(const Sphere& obstacle,
                                   float,
                                   Center c,
                                   float radius) {
  const Vec3 p = c.position, o = obstacle.position;
  const float x = p.x - o.x, y = p.y - o.y, z = p.z - o.z;
  const float sum = radius + obstacle.radius;
  const float error =
      (c.error + 0x1p-18f * (fabsf(x) + fabsf(y) + fabsf(z) + sum)) *
          (1.f + slack) +
      0x1p-60f;
  return compare_distance(x * x + y * y + z * z, sum, error);
}

template <class Shape>
__device__ inline Decision contact(const Shape& shape,
                                   float extent,
                                   Center c,
                                   float radius) {
  const Vec3 p = c.position, o = shape.pose.position;
  // The local distance is 1-Lipschitz. Two FK error radii cover the accepted
  // rotation stretch; the remaining term encloses FP32 projection and SDF
  // rounding.
  const float magnitude =
      fabsf(p.x - o.x) + fabsf(p.y - o.y) + fabsf(p.z - o.z) + extent + radius;
  const float error =
      (2.f * c.error + 0x1p-17f * magnitude) * (1.f + slack) + 0x1p-60f;
  return compare_distance(squared_outside_distance(shape, p), radius, error);
}

__device__ inline bool near_member(const BroadObject& object,
                                   Center c,
                                   float radius) {
  const Vec3 p = c.position, o = object.bound.position;
  // Round displacements toward zero so FP16 cannot increase the distance.
  const auto xy = __builtin_amdgcn_cvt_pkrtz(p.x - o.x, p.y - o.y);
  const float dz = p.z - o.z;
  const float reach = radius + 2.f * c.error;
  // Use the same outward padding as the grid for rotation stretch and rounding.
  const float r = (reach + object.bound.radius) * (1.f + 0x1p-8f) + 0x1p-60f;
  if (object.type == SphereType) {
    const auto z = __builtin_amdgcn_cvt_pkrtz(dz, 0.f);
    const float zz = __builtin_amdgcn_fdot2(z, z, 0.f, false);
    return !(__builtin_amdgcn_fdot2(xy, xy, zz, false) > r * r);
  }
  // Match the FP32 predicate even when both squares overflow.
  const float h = (reach + object.half_height) * (1.f + 0x1p-8f) + 0x1p-60f;
  return !(__builtin_amdgcn_fdot2(xy, xy, 0.f, false) > r * r ||
           dz * dz > h * h);
}

template <class Shape>
__device__ inline Decision classify_links(const Shape& shape,
                                          const BroadObject& object,
                                          const Robot& pose,
                                          unsigned links) {
  const float extent = object.bound.radius + object.half_height;
  for (; links; links &= links - 1) {
    const unsigned link = __ffs(links) - 1;
    const Group group = groups[link];
    const Decision broad =
        group.end - group.begin == 1
            ? Hit
            : contact(shape, extent, pose.bounds[link], group.radius);
    if (broad == Clear)
      continue;
    for (unsigned j = group.begin; j < group.end; ++j) {
      if (!near_member(object, pose.members[j], radii[j]))
        continue;
      const Decision member = contact(shape, extent, pose.members[j], radii[j]);
      if (member != Clear)
        return broad == Hit ? member : Recheck;
    }
  }
  return Clear;
}

template <bool Projected>
__device__ inline Decision classify(const Robot& pose,
                                    Scene scene,
                                    uint32_t id,
                                    uint64_t candidates) {
  if (has_ground && scene.grounds[id].height != scene.grounds[0].height)
    return Recheck;
  if (pose.base_hit)
    return Hit;
  const Range range = objects<Projected>(scene, id);
  const uint32_t links = uint32_t(candidates);
  // Obstacles 32 slots apart share a bit. Check every slot it represents.
  for (unsigned mask = candidates >> 32; mask; mask &= mask - 1) {
    for (size_t k = __ffs(mask) - 1; k < range.count; k += 32) {
      const size_t i = range.offset + k;
      const BroadObject object =
          Projected ? scene.broad_objects[i]
                    : BroadObject{scene.spheres[i], uint32_t(i), SphereType};
      Decision result;
      if (object.type == SphereType)
        result = classify_links(object.bound, object, pose, links);
      else if (object.type == BoxType)
        result = classify_links(scene.boxes[object.index], object, pose, links);
      else
        result =
            classify_links(scene.cylinders[object.index], object, pose, links);
      if (result != Clear)
        return result;
    }
  }
  return Clear;
}

using Fragment = _Float16 __attribute__((ext_vector_type(8)));
using Sums = float __attribute__((ext_vector_type(8)));

__device__ inline Fragment fragment(SphereKey key, unsigned lane) {
  Fragment f{};
  if (lane < 16)
    for (unsigned i = 0; i < 4; ++i)
      f[i] = key.xyzw[i];
  return f;
}
#endif

template <bool Projected>
__global__ void evaluate(const Robot* poses,
                         Scene scene,
                         const SphereKey* obstacles,
                         unsigned count,
                         unsigned chunk,
                         unsigned offset,
                         unsigned environments,
                         unsigned char* flags) {
#if defined(__gfx1201__)
  const size_t tile = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const unsigned pose_tiles = (chunk + 15) / 16;
  const size_t base = (tile / pose_tiles) * 16;
  if (base >= environments)
    return;
  const unsigned lane = threadIdx.x % 32, column = lane % 16;
  const unsigned p = (tile % pose_tiles) * 16 + column;
  const Robot& pose = poses[p < chunk ? p : chunk - 1];
  const size_t id = base + column;
  const size_t valid_id = id < environments ? id : environments - 1;
  const Range range = objects<Projected>(scene, valid_id);
  size_t ns = id < environments ? range.count : 0;
  for (unsigned delta = 8; delta; delta /= 2)
    ns = max(ns, __shfl_xor(ns, delta));

  // A mask per link would need up to 32 registers per pose/environment pair.
  uint64_t candidates[8]{};
  for (size_t k = 0; k < ns; ++k) {
    const uint64_t obstacle_bit = uint64_t{1} << (32 + k % 32);
    const SphereKey a = id < environments && k < range.count
                            ? obstacles[range.offset + k]
                            : SphereKey{{}, INFINITY};
    const Fragment af = fragment(a, lane);
    float biases[8];
    unsigned intervals[8];
    for (unsigned i = 0; i < 8; ++i) {
      biases[i] = __shfl(a.bias, (lane / 16) * 8 + i);
      if (Projected)
        intervals[i] = __shfl(a.interval, (lane / 16) * 8 + i);
    }
    // Unrolling keeps multiple links' WMMA operands live at once.
#pragma unroll 1
    for (unsigned link = 0; link < link_count; ++link) {
      const SphereKey b = pose.base_hit ? SphereKey{} : pose.keys[link];
      const Sums dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
          af, fragment(b, lane), Sums{});
      // Four integer products sum to at most 4*2048^2 = 2^24 in magnitude,
      // so the dot is exact. Rounding a bias sum <= 2*dot cannot exceed it.
      for (unsigned i = 0; i < 8; ++i)
        if (!(biases[i] + b.bias > 2.f * dot[i]) &&
            (!Projected ||
             ((intervals[i] + b.interval) & 0x80008000u) == 0x80008000u))
          candidates[i] |= obstacle_bit | (1u << link);
    }
  }
  if (p < chunk) {
    for (unsigned i = 0; i < 8; ++i) {
      const size_t e = base + (lane / 16) * 8 + i;
      if (e < environments)
        flags[e * count + offset + p] =
            classify<Projected>(pose, scene, e, candidates[i]);
    }
  }
#endif
}

__global__ void refine(const float* configurations,
                       Scene scene,
                       uint32_t count,
                       size_t total,
                       unsigned char* flags) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total && flags[i] == Recheck)
    flags[i] = tenkai_collision_one(
        TPL_FK_DOF ? configurations + (i % count) * TPL_FK_DOF : configurations,
        scene, i / count);
}

template <bool Projected>
inline void check(const DeviceScene& ctx,
                  const float* q,
                  unsigned count,
                  unsigned char* flags,
                  DeviceBuffer<unsigned char>& storage) {
  const unsigned capacity =
      std::min<size_t>(count, std::max<size_t>(1, (8u << 20) / sizeof(Robot)));
  storage.reserve(storage_product(capacity, sizeof(Robot)));
  Robot* poses = reinterpret_cast<Robot*>(storage.data());
  for (unsigned offset = 0; offset < count;) {
    const unsigned n = std::min(count - offset, capacity);
    prepare<Projected><<<(n + 127) / 128, 128>>>(
        TPL_FK_DOF ? q + size_t(offset) * TPL_FK_DOF : q, n, ctx.scene,
        ctx.sphere_scale, poses);
    cuda_check(cudaGetLastError(), "prepare collision grid");
    const size_t tiles =
        ((size_t(ctx.environment_count) + 15) / 16) * ((n + 15) / 16);
    evaluate<Projected><<<(tiles + 3) / 4, 128>>>(
        poses, ctx.scene, ctx.grid_obstacles.data(), count, n, offset,
        ctx.environment_count, flags);
    cuda_check(cudaGetLastError(), "evaluate collision grid");
    offset += n;
  }
  const size_t total = size_t(count) * ctx.environment_count;
  refine<<<(total + 127) / 128, 128>>>(q, ctx.scene, count, total, flags);
  cuda_check(cudaGetLastError(), "refine collision candidates");
}
}  // namespace tenkai_grid
#else
#define TENKAI_HAS_COLLISION_GRID 0
#endif
#endif
