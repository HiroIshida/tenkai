"""Batched multi-start inverse kinematics on CUDA and HIP."""

import ctypes as ct
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import numpy.typing as npt

from tenkai.build import Backend, CompileOptions, compile_library
from tenkai.compiler import control_joints
from tenkai.cuda import Options
from tenkai.ik_codegen import ik_sources
from tenkai.layout import BOX, CYLINDER, ENVIRONMENT, GROUND, SPHERE
from tenkai.modeling import KinematicModel, read_config
from tenkai.sdf import Geometry, pack_geometry
from tenkai.validation import check_count, control_bounds, unsigned_array


def build_ik(
    urdf: str | Path,
    spheres: str | Path,
    output: str | Path,
    *,
    link: str,
    options: Options = Options(),
    backend: Backend = "cuda",
    arch: str | None = None,
    cache: bool = True,
) -> "IKSolver":
    """Compile a solver for the root-relative pose of link, with the planner's joint order."""
    kin = KinematicModel.from_urdf(Path(urdf).read_text())
    config = read_config(Path(spheres).read_text())
    joints = control_joints(kin, config.control_joint_names)
    lower, upper, _ = control_bounds(joints)
    sources = ik_sources(kin, link, joints, config, options)
    with TemporaryDirectory(prefix="tenkai-ik-") as temporary:
        directory = Path(temporary)
        for name, source in sources.items():
            (directory / name).write_text(source)
        compiled = compile_library(
            directory,
            "bindings.cu",
            Path(output).resolve() / "libik.so",
            options=CompileOptions(backend=backend, arch=arch),
            cache=cache,
        )
    return IKSolver(
        compiled.library, tuple(config.control_joint_names), lower, upper, options.ground
    )


@dataclass(frozen=True)
class IKSolver:
    library: Path
    joint_names: tuple[str, ...]
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]
    ground: bool

    def solve(
        self,
        targets: npt.ArrayLike,
        initial: npt.ArrayLike,
        geometry: Geometry,
        environment_ids: npt.ArrayLike,
        *,
        iterations: int = 24,
        max_solutions: int = 8,
        position_tolerance: float = 1e-3,
        rotation_tolerance: float = 1e-2,
        min_distance: float = 0.01,
    ) -> list[npt.NDArray[np.float32]]:
        """Solve (batch, 7) xyz/xyzw targets, with one environment ID per target.

        Supply initial configurations in joint_names order. Shape (seeds, joints)
        shares seeds across targets. Shape (batch, seeds, joints) gives each target
        its own seeds. Uncontrolled joints stay at zero.

        Each result has shape (solutions, joints), possibly empty. Only final poses
        within the tolerances (meters, radians) and free of collisions are eligible.
        Starting at the first feasible seed, take the farthest remaining solution
        until its distance is <= min_distance or max_solutions is reached. The L2
        distance uses fractions of joint ranges and shortest turns for continuous joints.
        """
        check_count(iterations, "iterations")
        check_count(max_solutions, "max_solutions")
        if not 0 < position_tolerance <= math.sqrt(np.finfo(np.float32).max):
            raise ValueError("position_tolerance must be positive and squareable in float32")
        if not 0 < rotation_tolerance <= math.pi:
            raise ValueError("rotation_tolerance must be in (0, pi]")
        if not 0 <= min_distance <= math.sqrt(np.finfo(np.float32).max):
            raise ValueError("min_distance must be nonnegative and squareable in float32")

        poses = _float_array(targets, "targets").copy()
        if poses.ndim != 2 or poses.shape[1] != 7:
            raise ValueError("targets must have shape (batch, 7)")
        batch = len(poses)
        check_count(batch, "batch")
        quaternion = poses[:, 3:].astype(np.float64)
        norms = np.linalg.norm(quaternion, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("target quaternions must be nonzero")
        poses[:, 3:] = quaternion / norms

        q = _float_array(initial, "initial")
        n = len(self.joint_names)
        if q.ndim == 2 and q.shape[1] == n:
            stride = 0
        elif q.ndim == 3 and q.shape[0] == batch and q.shape[2] == n:
            stride = q.shape[1]
        else:
            raise ValueError(f"initial must have shape (seeds, {n}) or ({batch}, seeds, {n})")
        seeds = q.shape[-2]
        check_count(batch * seeds, "total seed count")
        if (q < self.lower.astype(np.float32)).any() or (q > self.upper.astype(np.float32)).any():
            raise ValueError("initial positions must be within joint limits")

        scene = pack_geometry(geometry, ground=self.ground)
        ids = unsigned_array(environment_ids, np.uint32, "environment_ids")
        if ids.shape != (batch,):
            raise ValueError("environment_ids must have shape (batch,)")
        if (ids >= len(scene.environments)).any():
            raise ValueError("environment ID out of range")

        limit = min(max_solutions, seeds)
        output = np.empty((batch, limit, n), dtype=np.float32)
        counts = np.empty(batch, dtype=np.uint32)
        error = self._native.ik_solve(
            batch,
            seeds,
            stride,
            iterations,
            limit,
            position_tolerance**2,
            (2 * math.sin(rotation_tolerance / 2)) ** 2,
            min_distance**2,
            poses,
            q,
            ids,
            scene.environments,
            len(scene.environments),
            scene.boxes,
            len(scene.boxes),
            scene.spheres,
            len(scene.spheres),
            scene.cylinders,
            len(scene.cylinders),
            scene.grounds,
            output,
            counts,
        )
        if error is not None:
            raise RuntimeError(error.decode())
        return [row[:count] for row, count in zip(output, counts, strict=True)]

    @cached_property
    def _native(self) -> ct.CDLL:
        lib = ct.CDLL(str(self.library))
        floats, indices, environments, boxes, spheres, cylinders, grounds = (
            np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
            for dtype in (np.float32, np.uint32, ENVIRONMENT, BOX, SPHERE, CYLINDER, GROUND)
        )
        lib.ik_solve.argtypes = [
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_float,
            ct.c_float,
            ct.c_float,
            floats,
            floats,
            indices,
            environments,
            ct.c_size_t,
            boxes,
            ct.c_size_t,
            spheres,
            ct.c_size_t,
            cylinders,
            ct.c_size_t,
            grounds,
            floats,
            indices,
        ]
        lib.ik_solve.restype = ct.c_char_p
        return lib


def _float_array(values: npt.ArrayLike, name: str) -> npt.NDArray[np.float32]:
    with np.errstate(over="ignore"):
        array = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite in float32")
    return array
