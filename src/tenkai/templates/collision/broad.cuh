#ifndef tenkai_f32_BROAD_INCLUDED
#define tenkai_f32_BROAD_INCLUDED
#include "sdf.cuh"
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_fp16.h>
#endif

#if defined(__gfx1201__)
// Keep contact-boundary queries on the same compiled FP32 predicate.
#define TENKAI_COLLISION_INLINE __noinline__
#else
#define TENKAI_COLLISION_INLINE inline
#endif

namespace tenkai_f32 {
#ifdef TENKAI_INDEXED_SCENE
constexpr int lattice_digits = 11;
#ifdef __HIPCC__
using Coordinates = _Float16 __attribute__((ext_vector_type(4)));
#else
using Coordinates = uint2;

__host__ __device__ inline unsigned half_pair(float x, float y) {
  const __half2 pair = __floats2half2_rn(x, y);
  unsigned bits;
  memcpy(&bits, &pair, sizeof(bits));
  return bits;
}
#endif

struct alignas(16) SphereKey {
  Coordinates xyzw;
  float bias;
  unsigned interval;
};

__host__ __device__ inline unsigned height_interval(int z, int h) {
  // Swapping the probe halves makes both high bits of the sum test h1+h2 >=
  // |z1-z2|.
  return unsigned(0x4000 + h + z) | (unsigned(0x4000 + h - z) << 16);
}

template <bool Projected>
__host__ __device__ inline SphereKey sphere_key(Sphere s,
                                                float half_height,
                                                float scale) {
  const float x = roundf(s.position.x * scale),
              y = roundf(s.position.y * scale);
  const float z = roundf(s.position.z * scale);
  const float r = ceilf((s.radius * scale) * (1.f + 0x1p-8f)) + 1;
  // Each center moves by at most sqrt(3)/2 lattice units. Round radii outward.
  const float h =
      Projected ? ceilf((half_height * scale) * (1.f + 0x1p-8f)) + 1 : 0;
  constexpr int limit = 1 << lattice_digits;
  if (fabsf(x) <= limit && fabsf(y) <= limit && fabsf(z) <= limit &&
      r <= limit && h <= limit) {
    const float depth = Projected ? 0.f : z;
#if defined(__gfx1201__)
    // Lattice coordinates are exact in FP16, so packed RTZ loses no bits.
    const auto xy = __builtin_amdgcn_cvt_pkrtz(x, y);
    const auto zr = __builtin_amdgcn_cvt_pkrtz(depth, r);
    const auto values = __builtin_bit_cast(
        Coordinates, __builtin_shufflevector(xy, zr, 0, 1, 2, 3));
#elif defined(__HIPCC__)
    const Coordinates values{_Float16(x), _Float16(y), _Float16(depth),
                             _Float16(r)};
#else
    const Coordinates values{half_pair(x, y), half_pair(depth, r)};
#endif
    return {values, 0.5f * (x * x + y * y + depth * depth - r * r),
            Projected ? height_interval(int(z), int(h)) : 0};
  }
  return {{}, -INFINITY, height_interval(0, limit)};
}

struct Center {
  Vec3 position;
  float error;
};

// Enclose both separate FP32 operations and a compiler-contracted FMA.
struct Estimate {
  float value, error;
  __device__ Estimate(float v, float e = 0) : value(v), error(e) {}
};
// Each evaluation can round by half an ulp. Only the nonnegative error
// sums need extra headroom for their own rounding and flushed subnormals.
constexpr float rounding = 0x1p-23f;
constexpr float slack = 0x1p-20f;
__device__ inline Estimate operator+(Estimate a, Estimate b) {
  return {a.value + b.value,
          (a.error + b.error + rounding * (fabsf(a.value) + fabsf(b.value))) *
                  (1.f + slack) +
              0x1p-122f};
}
__device__ inline Estimate operator-(Estimate a, Estimate b) {
  return a + Estimate(-b.value, b.error);
}
__device__ inline Estimate operator*(Estimate a, Estimate b) {
  float value = a.value * b.value;
  float error =
      fabsf(a.value) * b.error + fabsf(b.value) * a.error + a.error * b.error;
  return {value, (error + rounding * fabsf(value)) * (1.f + slack) + 0x1p-122f};
}
__device__ inline Center center(Estimate x, Estimate y, Estimate z) {
  const float expanded =
      (x.error + y.error + z.error) * (1.f + slack) + 0x1p-122f;
  if (!(isfinite(expanded) && isfinite(x.value) && isfinite(y.value) &&
        isfinite(z.value)))
    return {{}, INFINITY};
  return {{x.value, y.value, z.value}, expanded};
}

__device__ inline Sphere envelope(Center c, float radius) {
  return {c.position, (radius + c.error) * (1.f + slack) + 0x1p-122f};
}

#endif

#if defined(__gfx1201__) || \
    (defined(__CUDACC__) && defined(TENKAI_INDEXED_SCENE))
#define TENKAI_GROUPED_COLLISION
struct CenterBounds {
  Vec3 lo, hi;
};

template <size_t N>
__device__ inline CenterBounds center_bounds(const Vec3 (&points)[N]) {
  CenterBounds box{points[0], points[0]};
#pragma unroll
  for (size_t i = 1; i < N; ++i) {
    const Vec3 p = points[i];
    box.lo = {fminf(box.lo.x, p.x), fminf(box.lo.y, p.y), fminf(box.lo.z, p.z)};
    box.hi = {fmaxf(box.hi.x, p.x), fmaxf(box.hi.y, p.y), fmaxf(box.hi.z, p.z)};
  }
  return box;
}

__device__ inline float axis_gap(float alo, float ahi, float blo, float bhi) {
  return fmaxf(0.f, fmaxf(alo - bhi, blo - ahi));
}

__device__ inline float lower_squared_norm(float x, float y, float z) {
#ifdef __HIPCC__
  // Truncating displacements toward zero keeps the dot product conservative.
  const auto xy = __builtin_amdgcn_cvt_pkrtz(x, y);
  return __builtin_amdgcn_fdot2(xy, xy, z * z, false);
#else
  return x * x + y * y + z * z;
#endif
}

__device__ inline bool near_blocks(CenterBounds a,
                                   CenterBounds b,
                                   float ra,
                                   float rb) {
  float x = axis_gap(a.lo.x, a.hi.x, b.lo.x, b.hi.x);
  float y = axis_gap(a.lo.y, a.hi.y, b.lo.y, b.hi.y);
  float z = axis_gap(a.lo.z, a.hi.z, b.lo.z, b.hi.z);
  // Allow for the different FP32 summation order and flushed subnormals.
  float limit = squared_sum_of_radii(ra, rb) * 1.000001f + 0x1p-120f;
  return !(lower_squared_norm(x, y, z) > limit);
}

__device__ inline Sphere padded_probe(Sphere sphere) {
  const Vec3 p = sphere.position;
  const float d2 = p.x * p.x + p.y * p.y + p.z * p.z;
  sphere.radius = isfinite(d2) && sphere.radius < 0x1p60f
                      ? sphere.radius * (1.f + 0x1p-9f) + 0x1p-60f
                      : INFINITY;
  return sphere;
}

__device__ inline float projected_upper(ObstacleRange range, Sphere sphere) {
  return sphere.position.x * range.nx + sphere.position.y * range.ny +
         sphere.radius;
}

__device__ inline bool near_object(const BroadObject& object, Sphere probe) {
  const Vec3 p = probe.position, o = object.bound.position;
  const float x = p.x - o.x, y = p.y - o.y;
  // The host rotation tolerance also permits a small stretch in world space.
  const float r = object.bound.radius * (1.f + 0x1p-9f) + probe.radius;
  return !(x * x + y * y > r * r ||
           fabsf(p.z - o.z) > object.half_height + probe.radius);
}

#endif

template <typename Obstacle>
__device__ inline bool may_intersect(const Obstacle& obstacle,
                                     const Sphere& enclosing) {
  return intersects(obstacle, enclosing.position, enclosing.radius);
}

template <unsigned Types = AllTypes>
__device__ inline bool may_intersect(const Scene& scene,
                                     size_t environment_id,
                                     const Sphere& enclosing) {
  const Environment& env = scene.environments[environment_id];
  for (size_t i = 0; i < (Types & BoxType ? env.boxes.count : 0); ++i) {
    if (may_intersect(scene.boxes[env.boxes.offset + i], enclosing))
      return true;
  }
  for (size_t i = 0; i < (Types & SphereType ? env.spheres.count : 0); ++i) {
    if (may_intersect(scene.spheres[env.spheres.offset + i], enclosing))
      return true;
  }
  for (size_t i = 0; i < (Types & CylinderType ? env.cylinders.count : 0);
       ++i) {
    if (may_intersect(scene.cylinders[env.cylinders.offset + i], enclosing))
      return true;
  }
  if (has_ground) {
    if (may_intersect(scene.grounds[environment_id], enclosing))
      return true;
  }
  return false;
}

}  // namespace tenkai_f32
#endif
