"""Build and run robot-specific GPU RRT-Connect and ERT-Connect planners."""

import ctypes as ct
import math
import time
from collections.abc import Sequence, Set
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Any, Literal, Self, TypedDict

import numpy as np
import numpy.typing as npt

from tenkai.build import Backend, CompileOptions, compile_library
from tenkai.build import BuildInfo as BuildInfo
from tenkai.compiler import ControlJoint, ModelMetadata, generate
from tenkai.cuda import Options
from tenkai.layout import (
    BOX,
    CYLINDER,
    ENVIRONMENT,
    GROUND,
    RRT_CONFIG,
    RRT_RESULT,
    SPHERE,
    pack_struct,
)
from tenkai.sdf import Geometry, SpecializationType, pack_geometry
from tenkai.shortcut import ShortcutConfig, native_shortcut
from tenkai.validation import check_count

type Status = Literal["success", "round_limit", "node_limit", "invalid_start", "invalid_goal"]

STATUSES: tuple[Status, ...] = (
    "success",
    "round_limit",
    "node_limit",
    "invalid_start",
    "invalid_goal",
)

type ResolutionNorm = Literal["l2", "linf"]

RESOLUTION_NORMS: tuple[ResolutionNorm, ...] = ("l2", "linf")


@dataclass(frozen=True)
class RRTConfig:
    max_nodes: int = 8192
    max_rounds: int = 1024
    step_size: float = 1.0
    goal_bias: float = 0.1

    def __post_init__(self) -> None:
        check_count(self.max_nodes, "max_nodes", 2)
        check_count(self.max_rounds, "max_rounds")

        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        if not math.isfinite(self.goal_bias) or not 0 <= self.goal_bias <= 1:
            raise ValueError("goal_bias must be finite and between 0 and 1")


@dataclass(frozen=True)
class ERTConfig:
    """Sample a fraction of the experience between omega_min and omega_max.

    The per-joint exploration radius is eps times the sampled fraction.
    """

    omega_min: float = 0.05
    omega_max: float = 0.1
    eps: float = 5.0

    def __post_init__(self) -> None:
        if not 0 <= self.omega_min <= self.omega_max <= 1:
            raise ValueError("expected 0 <= omega_min <= omega_max <= 1")
        if not math.isfinite(self.eps) or self.eps < 0:
            raise ValueError("eps must be finite and nonnegative")

    def _native(
        self, experience: npt.ArrayLike, dimension: int
    ) -> tuple[npt.NDArray[np.float32], int, int, int, float]:
        with np.errstate(over="ignore"):
            path = np.ascontiguousarray(experience, dtype=np.float32)
        if path.ndim != 2 or path.shape[1] != dimension or len(path) < 2:
            raise ValueError("experience must have shape (waypoints >= 2, dimension)")
        if not np.isfinite(path).all():
            raise ValueError("experience must be finite in float32")

        last = len(path) - 1
        # A connection can traverse overlapping phases in reverse.
        check_count(2 * last + 1, "maximum experience path length")
        minimum = max(1, int(self.omega_min * last))
        maximum = max(minimum + 1, int(self.omega_max * last))
        return path, last, minimum, maximum, self.eps


class RRTResult(TypedDict):
    status: Status
    nodes: int
    rounds: int
    path_length: int


@dataclass
class RRTBuild:
    library: Path
    model: ModelMetadata
    toolchain: BuildInfo
    timings: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False

    def planner(
        self,
        geometry: Geometry,
        *,
        config: RRTConfig = RRTConfig(),
        problem_count: int = 1,
        batch_size: int | None = None,
        resolution: float = 0.05,
        resolution_norm: ResolutionNorm = "l2",
    ) -> "Planner":
        """Allocate a planner; close it explicitly or use it as a context manager.

        Edges are checked at interpolated configurations spaced at most resolution
        apart in resolution_norm ("l2" or "linf").

        batch_size bounds how many problems are searched at once, and with it the GPU
        search memory; a worker that finishes takes the next problem. None searches
        every problem at once.
        """
        return Planner(
            self.library,
            self.model,
            config,
            problem_count,
            geometry,
            resolution,
            resolution_norm,
            batch_size,
        )


def build_rrt(
    urdf: str | Path,
    spheres: str | Path,
    output: str | Path,
    *,
    options: Options = Options(),
    backend: Backend = "cuda",
    arch: str | None = None,
    max_registers: int | None = None,
    specialize_types: Set[SpecializationType] | None = None,
    cache: bool = True,
) -> RRTBuild:
    """Generate and compile both planners into output/librrt.so using nvcc or hipcc.

    Requires the selected GPU toolkit, but no GPU. Each call generates sources
    and model metadata; matching sources and compiler settings reuse a cached
    library. Pass cache=False to always compile. Use separate output directories
    for distinct builds.
    HIP defaults to gfx1201 (RX 9070 XT) and requires wave32 at runtime.
    The result includes codegen, nvcc/hipcc, and total wall times in seconds.
    Compilation time is zero on a cache hit.

    specialize_types adds a search kernel per planner for that union of sdf obstacle
    classes. Counts and poses stay dynamic. Each solve uses it if every
    referenced environment fits; otherwise the whole batch uses the generic
    kernel. None (the default) or all three classes builds only the generic
    kernel. An empty set specializes environments without Box, Sphere, or Cylinder.
    options.ground fixes Ground presence for every environment at compile time.
    """
    begin = time.perf_counter()
    compile_options = CompileOptions(backend=backend, arch=arch, max_registers=max_registers)

    directory = Path(output).resolve()
    with TemporaryDirectory(prefix="tenkai-sources-") as temporary:
        generated = Path(temporary)
        generation = generate(
            Path(urdf), Path(spheres), generated, options, specialize_types=specialize_types
        )
        model = generation.model
        if not model["control_joints"]:
            raise ValueError("RRT requires at least one control_joint_names entry")

        compiled = compile_library(
            generated,
            "rrt/bindings.cu",
            directory / "librrt.so",
            options=compile_options,
            cache=cache,
        )

    timings = {
        "codegen": generation.timings["total"],
        compiled.compiler_name: compiled.seconds,
        "total": time.perf_counter() - begin,
    }
    return RRTBuild(
        compiled.library, model, compiled.toolchain, timings, cache_hit=compiled.cache_hit
    )


def _integers(values: npt.ArrayLike, name: str) -> npt.NDArray[np.generic]:
    array = np.asarray(values)
    if array.dtype.kind in ("i", "u") or not array.size:
        return array

    # NumPy can infer float64 for a list mixing small ints and large uint64 seeds.
    exact = np.asarray(values, dtype=object)
    for value in exact.flat:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must contain integers")

    return exact


def unsigned_array[T: (np.uint32, np.uint64)](
    values: npt.ArrayLike, dtype: type[T], name: str
) -> npt.NDArray[T]:
    array = _integers(values, name)
    if array.size and (int(array.min()) < 0 or int(array.max()) > np.iinfo(dtype).max):
        raise ValueError(f"{name} values must fit {np.dtype(dtype).name}")

    return np.ascontiguousarray(array, dtype=dtype)


def sampling_space(
    joints: Sequence[ControlJoint], resolution: float, norm: ResolutionNorm
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return control bounds and per-joint resolution after checking them as the planner stores them.

    The native planner narrows these to float32, which can overflow, collapse
    an interval, or round a resolution to zero.
    """
    lower = np.array([joint["lower"] for joint in joints], dtype=np.float64)
    upper = np.array([joint["upper"] for joint in joints], dtype=np.float64)
    resolutions = np.full(len(joints), resolution, dtype=np.float64)

    with np.errstate(over="ignore"):
        lower32, upper32, resolution32 = (
            array.astype(np.float32) for array in (lower, upper, resolutions)
        )
    span = upper32.astype(np.float64) - lower32.astype(np.float64)
    fits = (span > 0) & (span <= np.finfo(np.float32).max)
    if not (np.isfinite(lower32).all() and np.isfinite(upper32).all() and fits.all()):
        raise ValueError("control joint bounds must be finite and increasing in float32")
    if not (np.isfinite(resolution32).all() and (resolution32 > 0).all()):
        raise ValueError("resolution must be finite and positive in float32")
    if norm not in RESOLUTION_NORMS:
        raise ValueError(f"resolution_norm must be one of {RESOLUTION_NORMS}")
    scaled = span / resolution32.astype(np.float64)
    steps = np.ceil(np.linalg.norm(scaled) if norm == "l2" else scaled.max())
    if steps > np.iinfo(np.uint32).max - 1:
        raise ValueError("resolution is too small for the control joint bounds")

    return lower, upper, resolutions


def _configure_library(library: ct.CDLL) -> None:
    def pointer_to(dtype: npt.DTypeLike) -> type[Any]:
        return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")

    floats, ids, seeds, flags = (
        pointer_to(t) for t in (np.float64, np.uint32, np.uint64, np.uint8)
    )

    library.rrt_error.argtypes = []
    library.rrt_error.restype = ct.c_char_p

    library.rrtc_create_scene.argtypes = [
        pointer_to(RRT_CONFIG),
        ct.c_uint32,
        ct.c_uint32,
        ct.c_uint32,
        pointer_to(ENVIRONMENT),
        pointer_to(BOX),
        ct.c_uint32,
        pointer_to(SPHERE),
        ct.c_uint32,
        pointer_to(CYLINDER),
        ct.c_uint32,
        pointer_to(GROUND),
        floats,
        floats,
        floats,
        ct.c_uint32,
        ct.POINTER(ct.c_void_p),
    ]
    library.rrtc_create_scene.restype = ct.c_int

    library.rrt_destroy.argtypes = [ct.c_void_p]
    library.rrt_destroy.restype = None

    # The optional shortcut config is passed by address or as NULL.
    library.rrt_solve.argtypes = [
        ct.c_void_p,
        floats,
        floats,
        ids,
        seeds,
        pointer_to(RRT_RESULT),
        ct.c_void_p,
    ]
    library.rrt_solve.restype = ct.c_int
    library.ertc_solve.argtypes = [
        *library.rrt_solve.argtypes,
        pointer_to(np.float32),
        ct.c_uint32,
        ct.c_uint32,
        ct.c_uint32,
        ct.c_double,
    ]
    library.ertc_solve.restype = ct.c_int

    library.rrt_path.argtypes = [
        ct.c_void_p,
        ct.c_uint32,
        floats,
        ct.c_uint32,
        ct.POINTER(ct.c_uint32),
    ]
    library.rrt_path.restype = ct.c_int

    library.rrt_paths.argtypes = [ct.c_void_p, floats, ct.c_uint64]
    library.rrt_paths.restype = ct.c_int

    library.rrt_check.argtypes = [ct.c_void_p, floats, ids, ct.c_uint32, flags]
    library.rrt_check.restype = ct.c_int


class Planner:
    """A reusable batch of planning problems with owned GPU search and scene buffers.

    Geometry is a list of sdf collision objects for one environment, or a list
    of such lists for multiple environments.
    Uncontrolled joints remain at zero.
    """

    def __init__(
        self,
        library: str | Path,
        model: ModelMetadata,
        config: RRTConfig,
        problem_count: int,
        geometry: Geometry,
        resolution: float,
        resolution_norm: ResolutionNorm = "l2",
        batch_size: int | None = None,
    ) -> None:
        check_count(problem_count, "problem_count")
        if batch_size is not None:
            check_count(batch_size, "batch_size")
        scene = pack_geometry(geometry, ground=model["ground"])

        self.problem_count = problem_count
        self.environment_count = len(scene.environments)
        self.dimension = len(model["control_joints"])
        self.fk_dof = len(model["input_joint_names"])
        if not 0 < self.dimension <= self.fk_dof:
            raise ValueError("model must have movable control joints")

        self.max_nodes = config.max_nodes
        self._path_lengths: list[int] | None = None
        lower, upper, resolutions = sampling_space(
            model["control_joints"], resolution, resolution_norm
        )

        self.handle = ct.c_void_p()
        self.library = ct.CDLL(str(Path(library).resolve()))
        _configure_library(self.library)

        status = self.library.rrtc_create_scene(
            pack_struct(RRT_CONFIG, **asdict(config)),
            problem_count,
            min(problem_count, batch_size or problem_count),
            self.environment_count,
            scene.environments,
            scene.boxes,
            len(scene.boxes),
            scene.spheres,
            len(scene.spheres),
            scene.cylinders,
            len(scene.cylinders),
            scene.grounds,
            lower,
            upper,
            resolutions,
            RESOLUTION_NORMS.index(resolution_norm),
            ct.byref(self.handle),
        )
        self.check(status)

    def check(self, status: int) -> None:
        if status:
            raise RuntimeError(self.library.rrt_error().decode())

    def _require_open(self) -> None:
        if not self.handle.value:
            raise RuntimeError("planner is closed")

    def close(self) -> None:
        if self.handle.value:
            self.library.rrt_destroy(self.handle)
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

    def solve(
        self,
        starts: npt.ArrayLike,
        goals: npt.ArrayLike,
        environment_ids: npt.ArrayLike,
        seeds: npt.ArrayLike,
        *,
        experience: npt.ArrayLike | None = None,
        ert: ERTConfig | None = None,
        shortcut: ShortcutConfig | None = None,
    ) -> list[RRTResult]:
        """Solve, optionally shorten, and replace the stored paths.

        Pass one experience of shape (waypoints, dimension) in control joint order
        to run ERT-Connect for the whole batch. Each problem maps the waypoints
        to its endpoints before searching. Detours require intermediate waypoints.
        max_nodes counts tree nodes. Both planners use max_rounds. step_size and goal_bias apply
        only to the default RRT-Connect search.

        Shortcutting uses the same per-problem seeds and environments as planning.
        path_length reports the final vertex count; nodes and rounds describe the search.
        """
        self._require_open()

        start = np.ascontiguousarray(starts, dtype=np.float64)
        goal = np.ascontiguousarray(goals, dtype=np.float64)
        ids = unsigned_array(environment_ids, np.uint32, "environment_ids")
        seed = unsigned_array(seeds, np.uint64, "seeds")
        if start.shape != (self.problem_count, self.dimension) or goal.shape != start.shape:
            raise ValueError("starts and goals must have shape (problem_count, dimension)")
        if ids.shape != (self.problem_count,) or seed.shape != ids.shape:
            raise ValueError("environment_ids and seeds must have shape (problem_count,)")
        if (ids >= self.environment_count).any():
            raise ValueError("environment ID out of range")

        solve = self.library.rrt_solve
        extra: tuple[object, ...] = ()
        if experience is not None:
            solve = self.library.ertc_solve
            extra = (ert or ERTConfig())._native(experience, self.dimension)
        elif ert is not None:
            raise ValueError("ert requires an experience path")

        shortcut_struct = None if shortcut is None else native_shortcut(shortcut)
        results = np.zeros(self.problem_count, dtype=RRT_RESULT)
        self._path_lengths = None
        status = solve(
            self.handle,
            start,
            goal,
            ids,
            seed,
            results,
            None if shortcut_struct is None else shortcut_struct.ctypes.data,
            *extra,
        )
        self.check(status)
        self._path_lengths = results["path_length"].tolist()

        return [
            {
                "status": STATUSES[code],
                "nodes": nodes,
                "rounds": rounds,
                "path_length": length,
            }
            for code, nodes, rounds, length in zip(
                results["status"].tolist(),
                results["node_count"].tolist(),
                results["rounds"].tolist(),
                self._path_lengths,
            )
        ]

    def path(self, problem_id: int) -> npt.NDArray[np.float64]:
        """Return a copy of the last path, with one column per control joint."""
        self._require_open()
        check_count(problem_id, "problem_id", 0)
        if problem_id >= self.problem_count:
            raise ValueError("problem_id out of range")

        lengths = self._require_paths()
        path = np.empty((lengths[problem_id], self.dimension), dtype=np.float64)
        length = ct.c_uint32()
        status = self.library.rrt_path(self.handle, problem_id, path, len(path), ct.byref(length))
        self.check(status)

        return path[: length.value].copy()

    def _require_paths(self) -> list[int]:
        self._require_open()
        if self._path_lengths is None:
            raise RuntimeError("RRT path unavailable; call solve first")
        return self._path_lengths

    def paths(self) -> list[npt.NDArray[np.float64]]:
        """Download all stored paths in one transfer, including empty failed paths."""
        lengths = self._require_paths()
        packed = np.empty((sum(lengths), self.dimension), dtype=np.float64)
        self.check(self.library.rrt_paths(self.handle, packed, len(packed)))

        paths: list[npt.NDArray[np.float64]] = []
        offset = 0
        for length in lengths:
            paths.append(packed[offset : offset + length].copy())
            offset += length
        return paths

    def collisions(
        self, configurations: npt.ArrayLike, environment_ids: npt.ArrayLike
    ) -> npt.NDArray[np.uint8]:
        """Check full FK configurations, in model['input_joint_names'] order."""
        self._require_open()

        q = np.ascontiguousarray(configurations, dtype=np.float64)
        ids = unsigned_array(environment_ids, np.uint32, "environment_ids")
        if q.ndim != 2 or q.shape[1] != self.fk_dof:
            raise ValueError(f"configurations must have shape (count, {self.fk_dof})")
        if ids.shape != (len(q),):
            raise ValueError("environment_ids must have shape (configuration count,)")
        if not np.isfinite(q).all():
            raise ValueError("configurations must be finite")
        if (ids >= self.environment_count).any():
            raise ValueError("environment ID out of range")

        flags = np.empty(len(q), dtype=np.uint8)
        status = self.library.rrt_check(self.handle, q, ids, len(q), flags)
        self.check(status)

        return flags
