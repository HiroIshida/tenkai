"""Build and run batched configuration collision checks on a GPU."""

import ctypes as ct
from _ctypes import CFuncPtr
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import numpy.typing as npt

from tenkai.build import Backend, BuildInfo, CompileOptions
from tenkai.compiler import ModelMetadata, compile_model
from tenkai.cuda import Options
from tenkai.layout import BOX, CYLINDER, ENVIRONMENT, GROUND, SPHERE
from tenkai.sdf import Geometry, SceneData, pack_geometry
from tenkai.validation import check_count, unsigned_array


@dataclass
class CollisionBuild:
    library: Path
    model: ModelMetadata
    toolchain: BuildInfo
    timings: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False

    def checker(self, geometry: Geometry) -> "CollisionChecker":
        """Upload the environments once and check batches until the checker is closed."""
        return CollisionChecker(self.library, self.model, geometry)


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


class CollisionChecker:
    """Own a batch of environments on the GPU. Use as a context manager or call close()."""

    def __init__(self, library: str | Path, model: ModelMetadata, geometry: Geometry) -> None:
        scene = self._load_scene(library, model, geometry)
        self._bind(
            self.library.collision_check,
            self.library.collision_destroy,
            self.library.collision_error,
        )
        create = self.library.collision_create_scene
        create.argtypes = [*SCENE_ARGUMENTS, ct.POINTER(ct.c_void_p)]
        create.restype = ct.c_int
        self.check(create(*scene_arguments(scene), ct.byref(self.handle)))

    def collisions(
        self, configurations: npt.ArrayLike, environment_ids: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.uint8]:
        """Check full FK configurations in model['input_joint_names'] order.

        With one environment ID per configuration, return a vector of flags.
        Omit IDs to check every pair and return flags[environment, configuration].
        """
        self._require_open()

        q = np.ascontiguousarray(configurations, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != self.fk_dof:
            raise ValueError(f"configurations must have shape (count, {self.fk_dof})")
        if not np.isfinite(q).all():
            raise ValueError("configurations must be finite")

        flags: npt.NDArray[np.uint8]
        if environment_ids is None:
            check_count(len(q) * self.environment_count, "collision pair count", 0)
            flags = np.empty((self.environment_count, len(q)), dtype=np.uint8)
            address = None
        else:
            ids = unsigned_array(environment_ids, np.uint32, "environment_ids")
            if ids.shape != (len(q),):
                raise ValueError("environment_ids must have shape (configuration count,)")
            if (ids >= self.environment_count).any():
                raise ValueError("environment ID out of range")
            flags = np.empty(len(q), dtype=np.uint8)
            address = ids.ctypes.data_as(ct.c_void_p)
        status = self._query(self.handle, q, address, len(q), flags)
        self.check(status)

        return flags

    def _load_scene(
        self, library: str | Path, model: ModelMetadata, geometry: Geometry
    ) -> SceneData:
        scene = pack_geometry(geometry, ground=model["ground"])
        self.environment_count = len(scene.environments)
        self.fk_dof = len(model["input_joint_names"])
        self.handle = ct.c_void_p()
        self.library = ct.CDLL(str(Path(library).resolve()))
        return scene

    def _bind(self, query: CFuncPtr, destroy: CFuncPtr, error: CFuncPtr) -> None:
        self._query = query
        self._destroy = destroy
        self._error = error
        query.argtypes = [
            ct.c_void_p,
            pointer_to(np.float64),
            ct.c_void_p,
            ct.c_uint32,
            pointer_to(np.uint8),
        ]
        query.restype = ct.c_int
        destroy.argtypes = [ct.c_void_p]
        destroy.restype = None
        error.argtypes = []
        error.restype = ct.c_char_p

    def check(self, status: int) -> None:
        if status:
            raise RuntimeError(self._error().decode())

    def _require_open(self) -> None:
        if not self.handle.value:
            raise RuntimeError(f"{type(self).__name__} is closed")

    def close(self) -> None:
        if self.handle.value:
            self._destroy(self.handle)
            self.handle = ct.c_void_p()

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def pointer_to(dtype: npt.DTypeLike) -> type[Any]:
    return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")


SCENE_ARGUMENTS: list[type[Any]] = [
    ct.c_uint32,
    pointer_to(ENVIRONMENT),
    pointer_to(BOX),
    ct.c_uint32,
    pointer_to(SPHERE),
    ct.c_uint32,
    pointer_to(CYLINDER),
    ct.c_uint32,
    pointer_to(GROUND),
]


def scene_arguments(scene: SceneData) -> tuple[object, ...]:
    return (
        len(scene.environments),
        scene.environments,
        scene.boxes,
        len(scene.boxes),
        scene.spheres,
        len(scene.spheres),
        scene.cylinders,
        len(scene.cylinders),
        scene.grounds,
    )
