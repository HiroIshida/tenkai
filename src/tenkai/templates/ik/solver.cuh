#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace ik {
constexpr int n = TPL_DIMENSION;
constexpr int fk_dof = TPL_FK_DOF;
constexpr float tau = 6.283185307179586f;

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

__device__ __forceinline__ void step(float* q, const float* target) {
  float dq[n];
  /* TPL_DELTA */

  float max_step = 0.5f;
#pragma unroll
  for (int i = 0; i < n; ++i)
    max_step = fmaxf(max_step, fabsf(dq[i]));
#pragma unroll
  for (int i = 0; i < n; ++i)
    q[i] += (0.5f / max_step) * dq[i];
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
  float e[6];
  /* TPL_RESIDUAL */
  return e[0] * e[0] + e[1] * e[1] + e[2] * e[2] <= position2 &&
         e[3] * e[3] + e[4] * e[4] + e[5] * e[5] <= rotation2;
}
}  // namespace ik
