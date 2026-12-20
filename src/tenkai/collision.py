"""Build and run batched configuration collision checks on a GPU."""

import ctypes as ct
from _ctypes import CFuncPtr
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from tenkai.build import Backend, BuildInfo, CompileOptions
from tenkai.codegen.emitter import Options
from tenkai.compiler import ModelMetadata, compile_model
from tenkai.scene import DeviceScene, load_scene_library, pointer_to
from tenkai.sdf import Geometry, pack_geometry
from tenkai.validation import check_count, unsigned_array


@dataclass
class ModelBuild:
    library: Path
    model: ModelMetadata
    toolchain: BuildInfo
    timings: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False

    def checker(self, geometry: Geometry) -> "CollisionChecker":
        """Upload the environments once and check batches until the checker is closed."""
        return CollisionChecker(self.library, self.model, geometry)


class CollisionBuild(ModelBuild):
    """A robot model compiled for collision queries alone."""


def build_collision(
    urdf: str | Path,
    spheres: str | Path,
    output: str | Path,
    *,
    options: Options = Options(),
    backend: Backend = "cuda",
    arch: str | None = None,
    max_registers: int | None = None,
    cache: bool = True,
) -> CollisionBuild:
    """Compile only the batch collision queries. Control joints are optional.

    A build returned by build_rrt already provides the same checker factory.
    """
    compiled, model, timings = compile_model(
        "collision",
        urdf,
        spheres,
        output,
        options,
        CompileOptions(backend=backend, arch=arch, max_registers=max_registers),
        cache=cache,
    )
    return CollisionBuild(compiled.library, model, compiled.toolchain, timings, compiled.cache_hit)


class CollisionChecker(DeviceScene):
    """Own a batch of environments on the GPU. Use as a context manager or call close()."""

    def __init__(self, library: str | Path, model: ModelMetadata, geometry: Geometry) -> None:
        scene = pack_geometry(geometry, ground=model["ground"])
        lib = load_scene_library(library)
        bind_collision_query(lib.collision_check)
        self.fk_dof = len(model["input_joint_names"])
        super().__init__(lib, scene, destroy=lib.collision_destroy, error=lib.collision_error)
        self._upload(scene)

    def collisions(
        self, configurations: npt.ArrayLike, environment_ids: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.uint8]:
        """Check full FK configurations in model['input_joint_names'] order.

        With one environment ID per configuration, return a vector of flags.
        Omit IDs to check every pair and return flags[environment, configuration].
        """
        return check_collisions(
            self, self.library.collision_check, self.fk_dof, configurations, environment_ids
        )


def check_collisions(
    scene: DeviceScene,
    query: CFuncPtr,
    fk_dof: int,
    configurations: npt.ArrayLike,
    environment_ids: npt.ArrayLike | None,
) -> npt.NDArray[np.uint8]:
    scene._require_open()
    q = np.ascontiguousarray(configurations, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != fk_dof:
        raise ValueError(f"configurations must have shape (count, {fk_dof})")
    if not np.isfinite(q).all():
        raise ValueError("configurations must be finite")

    flags: npt.NDArray[np.uint8]
    if environment_ids is None:
        check_count(len(q) * scene.environment_count, "collision pair count", 0)
        flags = np.empty((scene.environment_count, len(q)), dtype=np.uint8)
        address = None
    else:
        ids = unsigned_array(environment_ids, np.uint32, "environment_ids")
        if ids.shape != (len(q),):
            raise ValueError("environment_ids must have shape (configuration count,)")
        if (ids >= scene.environment_count).any():
            raise ValueError("environment ID out of range")
        flags = np.empty(len(q), dtype=np.uint8)
        address = ids.ctypes.data_as(ct.c_void_p)
    scene.check(query(scene.handle, q, address, len(q), flags))
    return flags


def bind_collision_query(query: CFuncPtr) -> None:
    query.argtypes = [
        ct.c_void_p,
        pointer_to(np.float64),
        ct.c_void_p,
        ct.c_uint32,
        pointer_to(np.uint8),
    ]
    query.restype = ct.c_int
