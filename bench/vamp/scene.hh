#pragma once

#include <vamp/collision/validity.hh>

namespace vamp {

template <typename V, typename X, typename Y, typename Z, typename R>
bool benchmark_sphere_environment_in_collision(
    const collision::Environment<V>& environment,
    X x_,
    Y y_,
    Z z_,
    R r_) {
  const V x = x_, y = y_, z = z_, radius = r_;
  const auto& geometry = *environment.benchmark;
  if (!(z - geometry.ground - radius).test_zero())
    return true;

  for (const auto& c : geometry.cylinders) {
    const V dx = x - c[0], dy = y - c[1], dz = z - c[2];
    const V px = dx * c[3] + dy * c[4] + dz * c[5];
    const V py = dx * c[6] + dy * c[7] + dz * c[8];
    const V pz = dx * c[9] + dy * c[10] + dz * c[11];
    const V radial = (px * px + py * py).sqrt() - c[12];
    const V axial = pz.abs() - c[13] * 0.5F;
    const V outside_r = radial.max(0.F), outside_z = axial.max(0.F);
    const V distance = (outside_r * outside_r + outside_z * outside_z).sqrt() -
                       (-radial.max(axial)).max(0.F);
    if (!(distance - radius).test_zero())
      return true;
  }
  return sphere_environment_in_collision(environment, x, y, z, radius);
}

}  // namespace vamp
