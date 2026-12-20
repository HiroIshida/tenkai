#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "planner.cuh"

#include "../collision/bindings.cuh"

/* TPL_LAYOUT_ASSERTS */

namespace {
struct Context : DeviceScene {
  size_t problem_count;
  model::RrtPlanner planner;

  Context(const tenkai::RrtConfig& config,
          size_t problems,
          size_t workers,
          const HostScene& host,
          const model::RrtSpace& space)
      : DeviceScene(host),
        problem_count(problems),
        planner(config,
                space,
                scene,
                environment_count,
                problems,
                host.environments.data,
                workers) {}
};

Context& context(void* handle) {
  if (!handle) {
    throw std::invalid_argument("null RRT handle");
  }

  return *static_cast<Context*>(handle);
}

}  // namespace

extern "C" const char* rrt_error() {
  return last_error.c_str();
}

extern "C" int rrtc_create_scene(const tenkai::RrtConfig* config,
                                 uint32_t problems,
                                 uint32_t workers,
                                 uint32_t environment_count,
                                 const model::Environment* environments,
                                 const model::Box* boxes,
                                 uint32_t box_count,
                                 const model::Sphere* spheres,
                                 uint32_t sphere_count,
                                 const model::Cylinder* cylinders,
                                 uint32_t cylinder_count,
                                 const model::Ground* grounds,
                                 const double* lower,
                                 const double* upper,
                                 const double* resolution,
                                 uint32_t resolution_norm,
                                 void** output) {
  return boundary([&] {
    if (!output) {
      throw std::invalid_argument("null RRT output handle");
    }
    *output = nullptr;

    if (!config || !problems || !workers || !environment_count || !lower ||
        !upper || !resolution ||
        resolution_norm > uint32_t(model::RrtNorm::LInf)) {
      throw std::invalid_argument("invalid RRT creation arguments");
    }

    model::RrtSpace space{};
    for (uint32_t d = 0; d < model::rrt_dimension; ++d) {
      space.lower[d] = Scalar(lower[d]);
      space.upper[d] = Scalar(upper[d]);
      space.resolution[d] = Scalar(resolution[d]);
    }
    space.norm = model::RrtNorm(resolution_norm);

    *output = new Context(*config, problems, workers,
                          {{environments, environment_count},
                           {boxes, box_count},
                           {spheres, sphere_count},
                           {cylinders, cylinder_count},
                           grounds},
                          space);
  });
}

extern "C" void rrt_destroy(void* handle) {
  delete static_cast<Context*>(handle);
}

static int solve(void* handle,
                 const double* starts,
                 const double* goals,
                 const uint32_t* environment_ids,
                 const uint64_t* seeds,
                 tenkai::RrtResult* output,
                 const tenkai::ShortcutConfig* shortcut,
                 model::ErtExperience experience) {
  return boundary([&] {
    auto& ctx = context(handle);
    if (!starts || !goals || !environment_ids || !seeds || !output) {
      throw std::invalid_argument("null RRT solve input/output");
    }

    std::vector<model::RrtProblem> problems(ctx.problem_count);
    for (size_t p = 0; p < problems.size(); ++p) {
      problems[p].environment_id = environment_ids[p];
      problems[p].seed = seeds[p];
      for (uint32_t d = 0; d < model::rrt_dimension; ++d) {
        problems[p].start[d] = Scalar(starts[p * model::rrt_dimension + d]);
        problems[p].goal[d] = Scalar(goals[p * model::rrt_dimension + d]);
      }
    }

    const auto results = ctx.planner.solve(problems, shortcut, experience);
    std::copy(results.begin(), results.end(), output);
  });
}

extern "C" int rrt_solve(void* handle,
                         const double* starts,
                         const double* goals,
                         const uint32_t* environment_ids,
                         const uint64_t* seeds,
                         tenkai::RrtResult* output,
                         const tenkai::ShortcutConfig* shortcut) {
  return solve(handle, starts, goals, environment_ids, seeds, output, shortcut,
               {});
}

extern "C" int ertc_solve(void* handle,
                          const double* starts,
                          const double* goals,
                          const uint32_t* environment_ids,
                          const uint64_t* seeds,
                          tenkai::RrtResult* output,
                          const tenkai::ShortcutConfig* shortcut,
                          const Scalar* points,
                          uint32_t last,
                          uint32_t min_inc,
                          uint32_t max_inc,
                          double eps) {
  return solve(handle, starts, goals, environment_ids, seeds, output, shortcut,
               {points, last, min_inc, max_inc, eps});
}

extern "C" int rrt_path(void* handle,
                        uint32_t problem,
                        double* output,
                        uint32_t capacity,
                        uint32_t* length) {
  return boundary([&] {
    const auto path = context(handle).planner.path(problem);
    if (!length || (!path.empty() && !output)) {
      throw std::invalid_argument("null RRT path output");
    }

    *length = static_cast<uint32_t>(path.size() / model::rrt_dimension);
    if (*length > capacity) {
      throw std::length_error("path output buffer too small");
    }

    std::copy(path.begin(), path.end(), output);
  });
}

extern "C" int rrt_paths(void* handle, double* output, uint64_t capacity) {
  return boundary([&] {
    const auto& planner = context(handle).planner;
    const size_t length = planner.path_vertex_count();
    if (length > capacity) {
      throw std::length_error("path output buffer too small");
    }
    if (length && !output) {
      throw std::invalid_argument("null RRT paths output");
    }
    const auto paths = planner.paths();
    if (!paths.empty()) {
      std::copy(paths.begin(), paths.end(), output);
    }
  });
}

extern "C" int rrt_check(void* handle,
                         const double* configurations,
                         const uint32_t* environment_ids,
                         uint32_t count,
                         unsigned char* output) {
  return collision_check(static_cast<Context*>(handle), configurations,
                         environment_ids, count, output);
}
