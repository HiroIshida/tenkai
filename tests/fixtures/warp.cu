#include <cuda_runtime.h>
#include <cassert>

// Each group of 8 lanes votes with its own mask; lanes outside it must not
// leak into the result.
__global__ void check_masks() {
  const unsigned lane = threadIdx.x;
  const unsigned mask = 0xffu << (lane / 8 * 8);
  assert(__ballot_sync(mask, lane & 1) == (0xaaaaaaaau & mask));
  assert(bool(__any_sync(mask, lane == 0)) == (lane < 8));
}

int main() {
  check_masks<<<1, 32>>>();
  assert(cudaGetLastError() == cudaSuccess);
  assert(cudaDeviceSynchronize() == cudaSuccess);
}
