# Panda assets

The Panda kinematics, joint limits, fixed open fingers, and 59 collision spheres
are adapted from
[`KavrakiLab/vamp` v0.6.4](https://github.com/KavrakiLab/vamp/blob/v0.6.4/resources/panda/panda_spherized.urdf),
distributed under [Apache 2.0](LICENSE-APACHE-2.0.txt).

This copy contains kinematics and collision spheres only; it does not include
meshes, visual geometry, inertial data, or simulator settings. The redundant mimic
declaration on the fixed right finger is removed. Joint origins and limits are
retained. Self collision uses the 690 sphere pairs (21 link pairs) from
[`Panda::fkcc_debug`](https://github.com/KavrakiLab/vamp/blob/v0.6.4/src/impl/vamp/robots/panda.hh).
The base sphere remains in self collision but is excluded from environment checks
because it extends below the ground plane.
