#pragma once
#include "collision.cuh"
#include "solver.cuh"

namespace ik {
__global__ void iterate(const float* targets,
                        const float* initial,
                        float* candidates,
                        float* scores,
                        size_t count,
                        uint32_t seeds,
                        uint32_t stride,
                        uint32_t iterations,
                        float position2,
                        float rotation2) {
  const size_t s = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= count)
    return;
  const size_t target = s / seeds;
  const size_t seed = target * stride + s % seeds;
  float q[n];
#pragma unroll
  for (int i = 0; i < n; ++i)
    q[i] = initial[seed * n + i];
  const bool converged =
      solve(q, targets + 7 * target, iterations, position2, rotation2);
  scores[s] = converged ? INFINITY : -1.0f;
#pragma unroll
  for (int i = 0; i < n; ++i)
    candidates[s * n + i] = q[i];
}

// Keep collision code and its register requirements out of the IK loop.
__global__ void reject_collisions(const float* candidates,
                                  float* scores,
                                  size_t count,
                                  uint32_t seeds,
                                  tenkai_f32::Scene scene,
                                  const uint32_t* environments) {
  const size_t s = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= count || scores[s] < 0)
    return;
  constexpr int controls[n] = {TPL_CONTROLS};
  float full[fk_dof] = {};
#pragma unroll
  for (int i = 0; i < n; ++i)
    full[controls[i]] = candidates[s * n + i];
  if (tenkai_collision_one(full, scene, environments[s / seeds]))
    scores[s] = -1.0f;
}

__device__ inline float distance2(const float* a, const float* b) {
  constexpr float lower[n] = {TPL_LOWER};
  constexpr float upper[n] = {TPL_UPPER};
  constexpr bool continuous[n] = {TPL_CONTINUOUS};
  float sum = 0;
#pragma unroll
  for (int i = 0; i < n; ++i) {
    float delta = fabsf(a[i] - b[i]);
    if (continuous[i])
      delta = fminf(delta, tau - delta);
    const float scaled = delta / (continuous[i] ? tau : upper[i] - lower[i]);
    sum += scaled * scaled;
  }
  return sum;
}

// One warp per target. Equal scores prefer the earliest seed.
__global__ void select(const float* candidates,
                       float* scores,
                       uint32_t seeds,
                       uint32_t limit,
                       float separation2,
                       float* output,
                       uint32_t* counts) {
  const uint32_t lane = threadIdx.x;
  const size_t target = blockIdx.x;
  candidates += target * seeds * n;
  scores += target * seeds;
  output += target * limit * n;
  const float* last = nullptr;
  uint32_t k = 0;
  for (; k < limit; ++k) {
    float best = -1;
    uint32_t index = UINT32_MAX;
    for (size_t s = lane; s < seeds; s += 32) {
      float score = scores[s];
      if (score < 0)
        continue;
      if (last) {
        score = fminf(score, distance2(candidates + s * n, last));
        scores[s] = score;
      }
      if (score > best) {
        best = score;
        index = uint32_t(s);
      }
    }
#pragma unroll
    for (int d = 16; d > 0; d /= 2) {
      const float other = __shfl_down_sync(0xffffffffu, best, d);
      const uint32_t j = __shfl_down_sync(0xffffffffu, index, d);
      if (other > best || (other == best && j < index)) {
        best = other;
        index = j;
      }
    }
    if (__shfl_sync(0xffffffffu, best, 0) <= separation2)
      break;
    index = __shfl_sync(0xffffffffu, index, 0);
    last = candidates + size_t(index) * n;
    for (int i = lane; i < n; i += 32)
      output[size_t(k) * n + i] = last[i];
  }
  if (lane == 0)
    counts[target] = k;
  for (size_t i = size_t(k) * n + lane; i < size_t(limit) * n; i += 32)
    output[i] = NAN;
}
}  // namespace ik
