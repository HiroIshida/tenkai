#pragma once
#include <hip/hip_runtime.h>
#include <stdexcept>

// Avoid separate runtime implementations for CUDA and HIP.
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemset hipMemset
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaGetLastError hipGetLastError
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaGetDevice hipGetDevice
#define cudaDeviceProp hipDeviceProp_t
#define cudaFuncAttributes hipFuncAttributes
#define cudaFuncGetAttributes hipFuncGetAttributes
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor \
  hipOccupancyMaxActiveBlocksPerMultiprocessor

inline hipError_t cudaGetDeviceProperties(hipDeviceProp_t* properties,
                                          int device) {
  const hipError_t error = hipGetDeviceProperties(properties, device);

  // The planner's groups, masks and shared state assume exactly 32 lanes.
  if (error == hipSuccess && properties->warpSize != 32) {
    throw std::invalid_argument(
        "tenkai HIP planners require a wave32 GPU (such as RX 9070 XT)");
  }

  return error;
}

// Wave32 executes participating lanes together; HIP's masked overloads add
// runtime mask validation to every collective.
__device__ inline void __syncwarp(unsigned) {
  __syncwarp();
}

__device__ inline int __any_sync(unsigned mask, int predicate) {
  return (static_cast<unsigned>(__ballot(predicate)) & mask) != 0;
}

__device__ inline unsigned __ballot_sync(unsigned mask, int predicate) {
  return static_cast<unsigned>(__ballot(predicate)) & mask;
}

template <typename T>
__device__ inline T __shfl_sync(unsigned, T value, int source, int width = 32) {
  return __shfl(value, source, width);
}

template <typename T>
__device__ inline T __shfl_down_sync(unsigned,
                                     T value,
                                     unsigned delta,
                                     int width = 32) {
  return __shfl_down(value, delta, width);
}
