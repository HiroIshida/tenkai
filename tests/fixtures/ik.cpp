#include <cmath>
#define __device__
#define __forceinline__ inline
#define __sinf sinf
#define __cosf cosf
inline float __frsqrt_rn(float x) {
  return 1.0f / sqrtf(x);
}
#include "solver.cuh"

extern "C" bool solve(float* q, const float* target, uint32_t iterations) {
  return ik::solve(q, target, iterations, 1e-8f, 1e-8f);
}
