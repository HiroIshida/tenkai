"""Native bindings and lifetime of GPU environments."""

import ctypes as ct
from _ctypes import CFuncPtr
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import numpy.typing as npt

from tenkai.layout import BOX, CYLINDER, ENVIRONMENT, GROUND, SPHERE
from tenkai.sdf import SceneData


class DeviceScene:
    """Own the native handle for one batch of GPU environments."""

    def __init__(
        self, library: ct.CDLL, scene: SceneData, *, destroy: CFuncPtr, error: CFuncPtr
    ) -> None:
        self.library = library
        self.environment_count = len(scene.environments)
        self.handle = ct.c_void_p()
        self._destroy = destroy
        self._error = error

    def _upload(self, scene: SceneData) -> None:
        create = self.library.collision_create_scene
        self.check(create(*scene_arguments(scene), ct.byref(self.handle)))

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


def load_scene_library(path: str | Path) -> ct.CDLL:
    library = ct.CDLL(str(Path(path).resolve()))
    library.collision_create_scene.argtypes = [*SCENE_ARGUMENTS, ct.POINTER(ct.c_void_p)]
    library.collision_create_scene.restype = ct.c_int
    library.collision_destroy.argtypes = [ct.c_void_p]
    library.collision_destroy.restype = None
    library.collision_error.argtypes = []
    library.collision_error.restype = ct.c_char_p
    return library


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
