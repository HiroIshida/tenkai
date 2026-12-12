#ifndef tenkai_f32_RRT_PLANNER_INCLUDED
#define tenkai_f32_RRT_PLANNER_INCLUDED
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common.cuh"
#include "ertc.cuh"
#include "generated_model.cuh"
#include "path_batch.cuh"
#include "rrtc.cuh"
#include "types.hpp"

namespace tenkai_f32 {
// Scene buffers are borrowed and must outlive the planner. Each of
// worker_count warps (default: one per problem) reuses its search storage for
// the next problem; a new solve invalidates the previous paths.
// With host ranges supplied, each environment's set of types must stay fixed.
class RrtPlanner {
 public:
  RrtPlanner(const tenkai::RrtConfig& config,
             const RrtSpace& space,
             Scene scene,
             size_t environment_count,
             size_t problem_count,
             const Environment* host_environments = nullptr,
             size_t worker_count = 0)
      : space_(space),
        scene_(scene),
        problem_count_(problem_count),
        worker_count_(worker_count ? std::min(worker_count, problem_count)
                                   : problem_count),
        config_(checked_config(config,
                               space,
                               environment_count,
                               problem_count,
                               worker_count_)),
        environment_types_(environment_count, AllTypes),
        problems_(problem_count),
        nodes_(storage_product(storage_product(worker_count_, config.max_nodes),
                               rrt_dimension)),
        parents_(storage_product(worker_count_, config.max_nodes)),
        trees_(storage_product(worker_count_, config.max_nodes)),
        paths_(storage_product(worker_count_, config.max_nodes)),
        results_(problem_count),
        preparation_(problem_count),
        next_problem_(1),
        path_batch_(problem_count) {
    // Without host ranges, borrowed device scenes must use the generic kernel.
    if (host_environments) {
      for (size_t i = 0; i < environment_count; ++i) {
        const auto& env = host_environments[i];
        environment_types_[i] = (env.boxes.count ? BoxType : 0) |
                                (env.spheres.count ? SphereType : 0) |
                                (env.cylinders.count ? CylinderType : 0);
      }
    }
  }

  std::vector<tenkai::RrtResult> solve(
      const std::vector<RrtProblem>& problems,
      const tenkai::ShortcutConfig* shortcut = nullptr,
      ErtExperience experience = {}) {
    unsigned types = 0;
    for (const auto& problem : problems) {
      types |= environment_types_[problem.environment_id];
    }

    solved_ = false;
    problems_.upload(problems.data(), problems.size());
    uint32_t max_length = config_.max_nodes;
    if (experience.points) {
      const size_t count =
          storage_product(size_t(experience.last) + 1, rrt_dimension);
      experience_.reserve(count);
      experience_.upload(experience.points, count);
      experience.points = experience_.data();
      selections_.reserve(storage_product(worker_count_, config_.max_nodes));
      max_length = 2 * experience.last + 1;
    }

    // Searches are deterministic, so a batch whose paths overflow the output
    // is solved again unchanged.
    std::vector<tenkai::RrtResult> result(problem_count_);
    do {
      tenkai_rrtc_prepare<<<
          static_cast<unsigned int>((problem_count_ - 1) / 128 + 1), 128>>>(
          problems_.data(), problem_count_, space_, scene_, preparation_.data(),
          next_problem_.data());
      cuda_check(cudaGetLastError(), "prepare RRT-Connect problems");

      const PathOutput output = path_batch_.output(shortcut, max_length);
      const tenkai::ShortcutConfig settings =
          shortcut ? *shortcut : tenkai::ShortcutConfig{};
      if ((types & ~rrt_specialized_types) == 0) {
        launch_solve<rrt_specialized_types>(output, settings, experience);
      } else {
        launch_solve<AllTypes>(output, settings, experience);
      }
      results_.download(result.data(), result.size());
    } while (!path_batch_.finish(result));

    solved_ = true;
    return result;
  }

  std::vector<Scalar> path(size_t problem_id) const {
    if (!solved_) {
      throw std::out_of_range("RRT path unavailable");
    }

    return path_batch_.path(problem_id);
  }

  std::vector<Scalar> paths() const {
    require_solved();
    return path_batch_.paths();
  }

  size_t path_vertex_count() const {
    require_solved();
    return path_batch_.length();
  }

 private:
  void require_solved() const {
    if (!solved_) {
      throw std::out_of_range("RRT path unavailable; call solve first");
    }
  }

  template <unsigned Types>
  void launch_solve(const PathOutput& output,
                    const tenkai::ShortcutConfig& shortcut,
                    ErtExperience experience) {
    const unsigned blocks = static_cast<unsigned>((worker_count_ - 1) / 4 + 1);
    if (experience.points) {
      // ERT reconstructs paths from phases, so it can reuse the path indices.
      tenkai_ertc<Types><<<blocks, 128>>>(
          problems_.data(), problem_count_, worker_count_, space_, scene_,
          config_, experience, nodes_.data(), parents_.data(), trees_.data(),
          paths_.data(), selections_.data(), results_.data(),
          preparation_.data(), next_problem_.data(), output, shortcut);
      cuda_check(cudaGetLastError(), "launch ERT-Connect");
    } else {
      tenkai_rrtc<Types><<<blocks, 128>>>(
          problems_.data(), problem_count_, worker_count_, space_, scene_,
          config_, nodes_.data(), parents_.data(), trees_.data(), paths_.data(),
          results_.data(), preparation_.data(), next_problem_.data(), output,
          shortcut);
      cuda_check(cudaGetLastError(), "launch RRT-Connect");
    }
    if (output.distances) {
      tenkai_shortcut<<<static_cast<unsigned int>((problem_count_ - 1) / 4 + 1),
                        128>>>(problems_.data(), problem_count_, space_, scene_,
                               output, shortcut, results_.data());
      cuda_check(cudaGetLastError(), "launch shortcut");
    }
  }

  static tenkai::RrtConfig checked_config(const tenkai::RrtConfig& config,
                                          const RrtSpace& space,
                                          size_t environments,
                                          size_t problems,
                                          size_t workers) {
    if (!environments || !problems) {
      throw std::invalid_argument("invalid RRT execution dimensions");
    }

    int device;
    cudaDeviceProp properties;
    cuda_check(cudaGetDevice(&device), "get CUDA device");
    cuda_check(cudaGetDeviceProperties(&properties, device),
               "get CUDA properties");
    const void* kernels[] = {
        reinterpret_cast<const void*>(tenkai_rrtc<AllTypes>),
        reinterpret_cast<const void*>(tenkai_ertc<AllTypes>),
        reinterpret_cast<const void*>(tenkai_shortcut),
        reinterpret_cast<const void*>(tenkai_ertc<rrt_specialized_types>),
        reinterpret_cast<const void*>(tenkai_rrtc<rrt_specialized_types>)};
    const size_t kernel_count = rrt_specialized_types == AllTypes ? 3 : 5;
    for (size_t i = 0; i < kernel_count; ++i) {
      cudaFuncAttributes attributes;
      cuda_check(cudaFuncGetAttributes(&attributes, kernels[i]),
                 "get RRT kernel attributes");
      if (workers > size_t(properties.maxGridSize[0]) ||
          (problems - 1) / 4 + 1 > size_t(properties.maxGridSize[0]) ||
          attributes.maxThreadsPerBlock < 128) {
        throw std::invalid_argument("RRT launch exceeds device/kernel limits");
      }

      int active_blocks;
      cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                     &active_blocks, kernels[i], 128, 0),
                 "check RRT occupancy");
      if (!active_blocks) {
        throw std::invalid_argument("RRT block cannot fit on an SM");
      }
    }

    return config;
  }

  RrtSpace space_;
  Scene scene_;
  size_t problem_count_;
  size_t worker_count_;
  tenkai::RrtConfig config_;
  std::vector<unsigned> environment_types_;
  bool solved_ = false;

  DeviceBuffer<RrtProblem> problems_;
  DeviceBuffer<Scalar> nodes_;
  DeviceBuffer<uint32_t> parents_;
  DeviceBuffer<RrtTree> trees_;
  DeviceBuffer<uint32_t> paths_;
  DeviceBuffer<Scalar> experience_;
  DeviceBuffer<uint32_t> selections_;
  DeviceBuffer<tenkai::RrtResult> results_;
  DeviceBuffer<RrtPreparation> preparation_;
  DeviceBuffer<uint32_t> next_problem_;
  PathBatch path_batch_;
};

}  // namespace tenkai_f32
#endif
