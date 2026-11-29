#ifndef tenkai_f32_RRT_MODEL_INCLUDED
#define tenkai_f32_RRT_MODEL_INCLUDED
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "../collision/broad.cuh"

namespace tenkai_f32 {
constexpr uint32_t rrt_dimension = TPL_DIMENSION;
constexpr uint32_t rrt_fk_dof = TPL_FK_DOF;
constexpr unsigned rrt_specialized_types = TPL_RRT_TYPES;
}  // namespace tenkai_f32

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
/* TPL_CACHED_COLLISION_FUNCTIONS */
#else
/* TPL_COLLISION_FUNCTIONS */
#endif

/* TPL_COLLISION_KERNEL */
#endif
