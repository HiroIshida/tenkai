#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>

#include <vamp/planning/rrtc.hh>
#include <vamp/random/halton.hh>
#include VAMP_ROBOT_HEADER

template <typename Model>
struct ScaledRobot : Model {
  using Configuration = typename Model::Configuration;
  inline static Configuration lower;
  inline static Configuration span;

  static void scale_configuration(Configuration& q) { q = q * span + lower; }
};

using Robot = ScaledRobot<VAMP_ROBOT_TYPE>;

constexpr auto rake = vamp::FloatVectorWidth;
using Environment = vamp::collision::Environment<vamp::FloatVector<rake>>;
using Path = vamp::planning::Path<Robot>;
using Halton = vamp::rng::Halton<Robot>;

// Copying the entire sampler would also copy its unused distribution engine.
struct HaltonState {
  Robot::Configuration b, n, d;
  std::size_t iterations;
};

struct Planner {
  std::vector<Environment> environments;
  vamp::planning::RRTCSettings settings;
  std::unordered_map<std::uint64_t, HaltonState> halton_states;
  Path path;
};

Robot::Configuration configuration(const float* values) {
  Robot::ConfigurationArray packed;
  std::copy_n(values, Robot::dimension, packed.begin());
  return Robot::Configuration(packed);
}

extern "C" {

Planner* vamp_create(const float* lower,
                     const float* upper,
                     std::uint32_t max_nodes,
                     std::uint32_t max_rounds,
                     float step_size) {
  Robot::lower = configuration(lower);
  Robot::span = configuration(upper) - Robot::lower;
  auto* planner = new Planner;
  planner->settings.range = step_size;
  planner->settings.max_samples = max_nodes;
  planner->settings.max_iterations = max_rounds;
  return planner;
}

void vamp_destroy(Planner* planner) {
  delete planner;
}

void vamp_prepare_seeds(Planner* planner,
                        const std::uint64_t* sorted_seeds,
                        std::size_t count) {
  Halton rng;
  std::uint64_t offset = 0;
  planner->halton_states.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto seed = sorted_seeds[i];
    for (; offset < seed; ++offset)
      rng.next();
    planner->halton_states.emplace(
        seed, HaltonState{rng.b, rng.n, rng.d, rng.iterations});
  }
}

void vamp_add_environment(Planner* planner,
                          const float* boxes,
                          std::uint32_t n_boxes,
                          const float* spheres,
                          std::uint32_t n_spheres,
                          const float* cylinders,
                          std::uint32_t n_cylinders,
                          float ground) {
  vamp::collision::Environment<float> environment;
  auto geometry = std::make_shared<vamp::collision::BenchmarkGeometry>();
  geometry->ground = ground;
  for (std::uint32_t i = 0; i < n_cylinders; ++i) {
    std::array<float, 14> row;
    std::copy_n(cylinders + 14 * i, 14, row.begin());
    geometry->cylinders.push_back(row);
  }
  environment.benchmark = geometry;
  for (std::uint32_t i = 0; i < n_boxes; ++i) {
    const auto* b = boxes + 15 * i;
    vamp::collision::Cuboid<float> box(
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10],
        b[11], b[12] * 0.5F, b[13] * 0.5F, b[14] * 0.5F);
    if (box.axis_3_z == 1.F)
      environment.z_aligned_cuboids.push_back(box);
    else
      environment.cuboids.push_back(box);
  }
  for (std::uint32_t i = 0; i < n_spheres; ++i) {
    const auto* s = spheres + 4 * i;
    environment.spheres.emplace_back(s[0], s[1], s[2], s[3]);
  }
  environment.sort();
  planner->environments.emplace_back(environment);
}

bool vamp_valid(const Planner* planner,
                std::uint32_t environment,
                const float* q) {
  Robot::ConfigurationBlock<rake> block;
  for (std::size_t i = 0; i < Robot::dimension; ++i)
    block[i] = q[i];
  return Robot::fkcc<rake>(planner->environments[environment], block);
}

std::uint32_t vamp_solve(Planner* planner,
                         std::uint32_t environment,
                         const float* start,
                         const float* goal,
                         std::uint64_t seed) {
  planner->path.clear();
  if (!vamp_valid(planner, environment, start) ||
      !vamp_valid(planner, environment, goal))
    return 0;
  auto rng = std::make_shared<Halton>();
  const auto state = planner->halton_states.find(seed);
  if (state == planner->halton_states.end()) {
    for (std::uint64_t i = 0; i < seed; ++i)
      rng->next();
  } else {
    rng->b = state->second.b;
    rng->n = state->second.n;
    rng->d = state->second.d;
    rng->iterations = state->second.iterations;
  }
  auto result = vamp::planning::RRTC<Robot, rake, VAMP_MOTION_DENSITY>::solve(
      configuration(start), configuration(goal),
      planner->environments[environment], planner->settings, rng);
  planner->path = std::move(result.path);
  return planner->path.size();
}

void vamp_path(const Planner* planner, float* output) {
  for (std::size_t i = 0; i < planner->path.size(); ++i) {
    const auto values = planner->path[i].to_array();
    std::copy_n(values.begin(), Robot::dimension,
                output + i * Robot::dimension);
  }
}

std::uint32_t vamp_sphere_count() {
  return Robot::n_spheres;
}

void vamp_spheres(const float* q, float* output) {
  Robot::ConfigurationBlock<rake> block;
  for (std::size_t i = 0; i < Robot::dimension; ++i)
    block[i] = q[i];
  Robot::Spheres<rake> spheres;
  Robot::sphere_fk<rake>(block, spheres);
  for (std::size_t i = 0; i < Robot::n_spheres; ++i) {
    output[4 * i] = spheres.x[{i, 0}];
    output[4 * i + 1] = spheres.y[{i, 0}];
    output[4 * i + 2] = spheres.z[{i, 0}];
    output[4 * i + 3] = spheres.r[{i, 0}];
  }
}

}  // extern "C"
