#ifndef TENKAI_COLLISION_GRID_INCLUDED
#define TENKAI_COLLISION_GRID_INCLUDED

#if defined(TENKAI_INDEXED_SCENE) && TPL_LINK_COUNT > 0 && TPL_LINK_COUNT <= 32
#define TENKAI_HAS_COLLISION_GRID 1
#include <algorithm>
#include <type_traits>

#include "../scene.cuh"

namespace tenkai_grid {
using namespace tenkai_f32;
constexpr unsigned link_count = TPL_LINK_COUNT;
// A candidate normally needs only one 64-bit load for its link.
using MemberIndex =
    std::conditional_t<(TPL_SPHERE_COUNT <= UINT16_MAX), uint16_t, uint32_t>;
struct alignas(8) Group {
  MemberIndex begin, end;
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
  // Small batches leave most CUs idle if each wave does both traversals.
  const unsigned i = (blockIdx.x / 2) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float* q =
      TPL_FK_DOF ? configurations + size_t(i) * TPL_FK_DOF : configurations;
  Robot& pose = poses[i];
  if (blockIdx.x % 2 == 0) {
    const Scene base{&empty_environment, nullptr, nullptr, nullptr,
                     scene.grounds};
    pose.base_hit = tenkai_collision_one(q, base, 0);
    return;
  }
  /* TPL_CENTERS */
  for (unsigned l = 0; l < link_count; ++l) {
    const Sphere ball = envelope(pose.bounds[l], groups[l].radius);
    SphereKey key = sphere_key<Projected>(ball, ball.radius, scale);
    if (Projected)
      key.interval = (key.interval << 16) | (key.interval >> 16);
    pose.keys[l] = key;
  }
}

#ifdef TENKAI_GROUPED_COLLISION
// Each lane holds eight pairs. Keep both masks in one register when possible.
using Mask = std::conditional_t<(link_count <= 16), uint32_t, uint64_t>;
constexpr unsigned mask_width = link_count <= 16 ? 16 : 32;
struct Candidate {
  unsigned cell;
  Mask mask;
};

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
  const float dx = p.x - o.x, dy = p.y - o.y;
  const float dz = p.z - o.z;
  const float reach = radius + 2.f * c.error;
  // Use the same outward padding as the grid for rotation stretch and rounding.
  const float r = (reach + object.bound.radius) * (1.f + 0x1p-8f) + 0x1p-60f;
  if (object.type == SphereType)
    return !(lower_squared_norm(dx, dy, dz) > r * r);
  // Match the FP32 predicate even when both squares overflow.
  const float h = (reach + object.half_height) * (1.f + 0x1p-8f) + 0x1p-60f;
  return !(lower_squared_norm(dx, dy, 0.f) > r * r || dz * dz > h * h);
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
    // Overlap member loads across the FP16 rejection test.
#pragma unroll 4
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
                                    Range range,
                                    Mask candidates) {
  const unsigned links = candidates & ((Mask{1} << mask_width) - 1);
  // Check every obstacle represented by a shared bit in a long row.
  for (unsigned mask = candidates >> mask_width; mask; mask &= mask - 1) {
    for (size_t k = __ffs(mask) - 1; k < range.count; k += mask_width) {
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

#ifdef __HIPCC__
using Fragment = _Float16 __attribute__((ext_vector_type(8)));

__device__ inline Fragment fragment(SphereKey key, bool left) {
  Fragment f{};
  // Zeroing A alone cancels K=8..15, so B needs no lane predicate.
  if (!left || threadIdx.x < 16)
    f.lo = key.xyzw;
  return f;
}

__device__ inline void tile_dot(Fragment a, Fragment b, float (&dot)[8]) {
  using Sums = float __attribute__((ext_vector_type(8)));
  const Sums sums =
      __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, Sums{});
  memcpy(dot, &sums, sizeof(sums));
}

__device__ inline unsigned tile_row(unsigned lane, unsigned i) {
  return (lane / 16) * 8 + i;
}
__device__ inline unsigned tile_column(unsigned lane, unsigned) {
  return lane % 16;
}
template <typename T>
__device__ inline T pose_value(T value, unsigned) {
  return value;
}
#else
// A group of four lanes supplies one FP16 pair apiece for K=8. The two
// copies of each key in the warp supply XY and ZR without a staging buffer.
__device__ inline uint2 fragment(SphereKey key, bool left) {
  const unsigned lane = threadIdx.x;
  const unsigned word = lane < 16 ? key.xyzw.x : key.xyzw.y;
  const unsigned src = lane / 4 + (lane % 2) * 16;
  const uint2 f{__shfl_sync(0xffffffffu, word, src),
                __shfl_sync(0xffffffffu, word, src + 8)};
  return left && (lane & 2) ? uint2{} : f;
}

__device__ inline void tile_dot(uint2 a, uint2 b, float (&dot)[8]) {
#pragma unroll
  for (unsigned i = 0; i < 8; i += 4) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
        : "=f"(dot[i]), "=f"(dot[i + 1]), "=f"(dot[i + 2]), "=f"(dot[i + 3])
        : "r"(a.x), "r"(a.y), "r"(i ? b.y : b.x), "f"(0.f));
  }
}

// The four outputs of each MMA span two adjacent columns on rows eight apart.
__device__ inline unsigned tile_row(unsigned lane, unsigned i) {
  return lane / 4 + (i & 2) * 4;
}
__device__ inline unsigned tile_column(unsigned lane, unsigned i) {
  return (lane % 4) * 2 + (i & 1) + (i / 4) * 8;
}
template <typename T>
__device__ inline T pose_value(T value, unsigned column) {
  return __shfl_sync(0xffffffffu, value, column);
}
#endif
#endif

template <bool Projected>
__global__ void evaluate(const Robot* poses,
                         Scene scene,
                         const GridRow* rows,
                         const SphereKey* obstacles,
                         unsigned count,
                         unsigned chunk,
                         unsigned offset,
                         unsigned environments,
                         unsigned char* flags) {
#ifdef TENKAI_GROUPED_COLLISION
  const unsigned pose_tiles = (chunk + 15) / 16;
  const unsigned base = (blockIdx.x / pose_tiles) * 16;
  const unsigned first_pose = (blockIdx.x % pose_tiles) * 16;
  const unsigned lane = threadIdx.x, index = lane % 16;
  const unsigned source = first_pose + index;
  const Robot& pose = poses[source < chunk ? source : chunk - 1];
  const GridRow row =
      base + index < environments ? rows[base + index] : GridRow{};
  const size_t ns = __shfl_sync(0xffffffffu, row.objects.count, 0);

  Mask candidates[8]{};
  for (size_t k = 0; k < ns; ++k) {
    const Mask obstacle_bit = Mask{1} << (mask_width + k % mask_width);
    const SphereKey a = k < row.objects.count
                            ? obstacles[row.objects.offset + k]
                            : SphereKey{{}, INFINITY};
    const auto af = fragment(a, true);
    float biases[8];
    unsigned intervals[8];
    for (unsigned i = 0; i < 8; ++i) {
      biases[i] = __shfl_sync(0xffffffffu, a.bias, tile_row(lane, i));
      if (Projected)
        intervals[i] = __shfl_sync(0xffffffffu, a.interval, tile_row(lane, i));
    }
    // Overlap two link loads without keeping the entire robot in registers.
#pragma unroll 2
    for (unsigned link = 0; link < link_count; ++link) {
      const SphereKey b = pose.keys[link];
      float dot[8];
      tile_dot(af, fragment(b, false), dot);
      // Four integer products sum to at most 4*2048^2 = 2^24 in magnitude,
      // so the dot is exact. Rounding a bias sum <= dot cannot exceed it.
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned column = tile_column(lane, i);
        const float bias = pose_value(b.bias, column);
        const unsigned interval = pose_value(b.interval, column);
        if (!(biases[i] + bias > dot[i]) &&
            (!Projected ||
             ((intervals[i] + interval) & 0x80008000u) == 0x80008000u))
          candidates[i] |= obstacle_bit | (1u << link);
      }
    }
  }
  // One wave owns the tile. Compact sparse hits so the shape tests run
  // with full waves instead of eight independent sets of active lanes.
  __shared__ Candidate queue[16 * 16];
  unsigned total = 0;
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned r = tile_row(lane, i), column = tile_column(lane, i);
    const unsigned p = first_pose + column;
    const unsigned env = __shfl_sync(0xffffffffu, row.environment, r);
    const bool different =
        __shfl_sync(0xffffffffu, int(row.different_ground), r);
    const bool base_hit = pose_value(int(pose.base_hit), column);
    const bool valid = p < chunk && base + r < environments;
    const bool pending = valid && !different && !base_hit && candidates[i];
    const unsigned active = __ballot_sync(0xffffffffu, pending);
    if (pending) {
      const unsigned rank = __popc(active & ((1u << lane) - 1));
      queue[total + rank] = {r * 16 + column, candidates[i]};
    } else if (valid) {
      flags[size_t(env) * count + offset + p] = different  ? Recheck
                                                : base_hit ? Hit
                                                           : Clear;
    }
    total += __popc(active);
  }
  __syncwarp();
  for (unsigned i = lane; i < total; i += 32) {
    const Candidate item = queue[i];
    const GridRow target = rows[base + item.cell / 16];
    const unsigned j = first_pose + item.cell % 16;
    flags[size_t(target.environment) * count + offset + j] =
        classify<Projected>(poses[j], scene, target.objects, item.mask);
  }
#endif
}

using FlagWord = unsigned long long;

__global__ void refine(const float* configurations,
                       Scene scene,
                       uint32_t count,
                       size_t total,
                       unsigned width,
                       unsigned char* flags) {
  const size_t first = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * width;
  if (first >= total)
    return;

  // Only Recheck sets bit 1. Most words can skip the entire FP32 traversal.
  FlagWord pending = 0;
  if (width == 1)
    pending = flags[first];
  else if (total - first >= sizeof(pending))
    memcpy(&pending, flags + first, sizeof(pending));
  else
    for (size_t j = 0; j < total - first; ++j)
      pending |= FlagWord(flags[first + j]) << (8 * j);
  pending &= 0x0101010101010101ull * Recheck;
  for (; pending; pending &= pending - 1) {
    const size_t i = first + (__ffsll(pending) - 1) / 8;
    flags[i] = tenkai_collision_one(
        TPL_FK_DOF ? configurations + (i % count) * TPL_FK_DOF : configurations,
        scene, i / count);
  }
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
    prepare<Projected><<<2 * ((n + 31) / 32), 32>>>(
        TPL_FK_DOF ? q + size_t(offset) * TPL_FK_DOF : q, n, ctx.scene,
        ctx.sphere_scale, poses);
    cuda_check(cudaGetLastError(), "prepare collision grid");
    const size_t tiles =
        ((size_t(ctx.environment_count) + 15) / 16) * ((n + 15) / 16);
    evaluate<Projected><<<tiles, 32>>>(poses, ctx.scene, ctx.grid_rows.data(),
                                       ctx.grid_obstacles.data(), count, n,
                                       offset, ctx.environment_count, flags);
    cuda_check(cudaGetLastError(), "evaluate collision grid");
    offset += n;
  }
  const size_t total = size_t(count) * ctx.environment_count;
  // A different ground forces entire rows through FP32. Keep those lanes
  // parallel instead of serializing eight traversals per thread.
  const unsigned width = ctx.varying_ground ? 1 : sizeof(FlagWord);
  const unsigned per_block = 128 * width;
  refine<<<(total + per_block - 1) / per_block, 128>>>(q, ctx.scene, count,
                                                       total, width, flags);
  cuda_check(cudaGetLastError(), "refine collision candidates");
}
}  // namespace tenkai_grid
#else
#define TENKAI_HAS_COLLISION_GRID 0
#endif
#endif
