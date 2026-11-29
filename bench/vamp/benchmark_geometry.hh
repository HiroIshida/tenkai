#pragma once

#include <array>
#include <vector>

namespace vamp::collision {

struct BenchmarkGeometry {
  float ground;
  std::vector<std::array<float, 14>> cylinders;
};

}  // namespace vamp::collision
