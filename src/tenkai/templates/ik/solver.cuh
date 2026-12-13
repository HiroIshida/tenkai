#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace ik {
constexpr int n = TPL_DIMENSION;
constexpr int fk_dof = TPL_FK_DOF;
constexpr int triangle = n * (n + 1) / 2;
constexpr float tau = 6.283185307179586f;

__device__ __forceinline__ void pose_jacobian(const float* q,
                                              float* pose,
                                              float jacobian[6][n]) {
  /* TPL_POSE_JACOBIAN */
}

__device__ __forceinline__ void step(float* q, const float* target);

__device__ __forceinline__ void project(float* q) {
  constexpr float lower[n] = {TPL_LOWER};
  constexpr float upper[n] = {TPL_UPPER};
  constexpr bool continuous[n] = {TPL_CONTINUOUS};
#pragma unroll
  for (int i = 0; i < n; ++i) {
    if (continuous[i]) {
      q[i] -= tau * floorf(q[i] / tau + 0.5f);
    } else {
      q[i] = fminf(upper[i], fmaxf(lower[i], q[i]));
    }
  }
}

// target * conjugate(current) expresses the rotation in the Jacobian's frame.
__device__ __forceinline__ void residual(const float* target,
                                         const float* p,
                                         float* e) {
  e[0] = target[0] - p[0];
  e[1] = target[1] - p[1];
  e[2] = target[2] - p[2];
  const float x = target[3], y = target[4], z = target[5], w = target[6];
  const float dot = x * p[3] + y * p[4] + z * p[5] + w * p[6];
  const float sign = copysignf(2.0f, dot);
  e[3] = sign * (x * p[6] - w * p[3] - y * p[5] + z * p[4]);
  e[4] = sign * (y * p[6] - w * p[4] - z * p[3] + x * p[5]);
  e[5] = sign * (z * p[6] - w * p[5] - x * p[4] + y * p[3]);
}

__device__ __forceinline__ bool solve(float* q,
                                      const float* target,
                                      uint32_t iterations,
                                      float position2,
                                      float rotation2) {
  project(q);
#pragma unroll 1
  for (uint32_t it = 0; it < iterations; ++it) {
    step(q, target);
    project(q);
  }
  float p[7], unused[6][n], e[6];
  pose_jacobian(q, p, unused);
  residual(target, p, e);
  return e[0] * e[0] + e[1] * e[1] + e[2] * e[2] <= position2 &&
         e[3] * e[3] + e[4] * e[4] + e[5] * e[5] <= rotation2;
}

__device__ __forceinline__ int offset(int i, int j) {
  return i * (i + 1) / 2 + j;
}

// The packed lower triangle holds L with reciprocal diagonal after factoring.
__device__ __forceinline__ void cholesky(float* h, float* rhs) {
#pragma unroll
  for (int i = 0; i < n; ++i) {
#pragma unroll
    for (int j = 0; j <= i; ++j) {
      float a = h[offset(i, j)];
#pragma unroll
      for (int k = 0; k < j; ++k)
        a -= h[offset(i, k)] * h[offset(j, k)];
      h[offset(i, j)] = i == j ? 1.0f / sqrtf(a) : a * h[offset(j, j)];
    }
#pragma unroll
    for (int j = 0; j < i; ++j)
      rhs[i] -= h[offset(i, j)] * rhs[j];
    rhs[i] *= h[offset(i, i)];
  }
#pragma unroll
  for (int i = n - 1; i >= 0; --i) {
#pragma unroll
    for (int j = i + 1; j < n; ++j)
      rhs[i] -= h[offset(j, i)] * rhs[j];
    rhs[i] *= h[offset(i, i)];
  }
}

__device__ __forceinline__ void step(float* q, const float* target) {
  float p[7], jacobian[6][n], e[6];
  pose_jacobian(q, p, jacobian);
  residual(target, p, e);

  float h[triangle] = {}, dq[n] = {};
#pragma unroll
  for (int r = 0; r < 6; ++r) {
    // A quarter-meter lever arm balances rotation and position errors.
    const float weight = r < 3 ? 1.0f : 0.0625f;
#pragma unroll
    for (int i = 0; i < n; ++i) {
      const float a = weight * jacobian[r][i];
      dq[i] += a * e[r];
#pragma unroll
      for (int j = 0; j <= i; ++j)
        h[offset(i, j)] += a * jacobian[r][j];
    }
  }
#pragma unroll
  for (int i = 0; i < n; ++i)
    h[offset(i, i)] += 1e-3f;
  cholesky(h, dq);

  float max_step = 0.5f;
#pragma unroll
  for (int i = 0; i < n; ++i)
    max_step = fmaxf(max_step, fabsf(dq[i]));
#pragma unroll
  for (int i = 0; i < n; ++i)
    q[i] += (0.5f / max_step) * dq[i];
}
}  // namespace ik
