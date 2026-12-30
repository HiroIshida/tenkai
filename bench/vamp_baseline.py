"""VAMP RRT-Connect with the benchmark robot models and obstacle semantics."""

import ctypes as ct
import re
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import numpy.typing as npt
from numpy.lib.recfunctions import structured_to_unstructured
from problems import CONFIG, RESOLUTION, Batch, ProblemSet, sha256

from tenkai import sdf
from tenkai.compiler import ModelMetadata

SOURCE = Path(__file__).with_name("vamp")
MODEL_HASHES = {
    "Fetch": (
        "7d12a318714142f348cbde910ccb1262316103962d458a103f7f3b953ad84249",
        "03b2cdf9d20643cc96b28757d98901508207ceb53d26d3a092269cb5ec66a471",
        "1f3d80e407c2d3d8ca66c0739ffbd167b5bdc3c795b61a027680d91ffd2a4247",
    ),
    "Panda": (
        "5d0db34a8f2fc5c731cf618caf56d4e1554eb125eea20a0d2ec83f60224bd5b9",
        "19825963a762d37425b29fde1148745df4ff1480ce4394af8b57cd567867216f",
        "5f3b744a01b248452cf88f01e686fec10b6e4d5adbc40a6b252bb6fb30ff2232",
    ),
}
FloatArray = npt.NDArray[np.float32]
FLOATS = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def build_vamp(urdf: Path, spheres: Path, output: Path) -> ct.CDLL:
    hashes = (sha256(urdf), sha256(spheres))
    robot = next((name for name, expected in MODEL_HASHES.items() if hashes == expected[:2]), None)
    if robot is None:
        raise ValueError("the VAMP baseline requires a bundled Fetch or Panda model")
    include = Path(str(distribution("vamp-planner").locate_file("include")))
    header = Path(f"vamp/robots/{robot.lower()}.hh")
    if sha256(include / header) != MODEL_HASHES[robot][2]:
        raise ValueError(
            f"the VAMP {robot} adapter requires the headers shipped with vamp-planner 0.6.4"
        )
    overlay = output.resolve() / "include"
    files = {
        str(header): adapt_robot((include / header).read_text(), robot),
        "vamp/collision/environment.hh": adapt_environment(
            (include / "vamp/collision/environment.hh").read_text()
        ),
    }
    for name, source in files.items():
        path = overlay / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != source:
            path.write_text(source)
    build = output.resolve() / "build"
    with (output / "build.log").open("w") as log:
        for command in (
            [
                "cmake",
                "-S",
                str(SOURCE),
                "-B",
                str(build),
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DVAMP_INCLUDE={include}",
                f"-DVAMP_OVERLAY={overlay}",
                f"-DVAMP_ROBOT={robot}",
                f"-DVAMP_MOTION_DENSITY={round(1 / RESOLUTION)}",
            ],
            ["cmake", "--build", str(build), "--parallel", "2"],
        ):
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"VAMP build failed; see {output / 'build.log'}")
    return ct.CDLL(str(build / "libtenkai_vamp.so"))


@contextmanager
def planner(library: ct.CDLL, model: ModelMetadata, cases: ProblemSet) -> Iterator["VampPlanner"]:
    instance = VampPlanner(library, model, cases)
    try:
        yield instance
    finally:
        library.vamp_destroy(instance.handle)


class VampPlanner:
    def __init__(self, library: ct.CDLL, model: ModelMetadata, cases: ProblemSet) -> None:
        self.library = library
        library.vamp_sphere_count.argtypes = []
        library.vamp_sphere_count.restype = ct.c_uint32
        self.sphere_count = int(library.vamp_sphere_count())
        library.vamp_create.argtypes = [FLOATS, FLOATS, ct.c_uint32, ct.c_uint32, ct.c_float]
        library.vamp_create.restype = ct.c_void_p
        library.vamp_destroy.argtypes = [ct.c_void_p]
        library.vamp_destroy.restype = None
        library.vamp_prepare_seeds.argtypes = [
            ct.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.uint64, ndim=1, flags="C_CONTIGUOUS"),
            ct.c_size_t,
        ]
        library.vamp_prepare_seeds.restype = None
        library.vamp_add_environment.argtypes = [
            ct.c_void_p,
            FLOATS,
            ct.c_uint32,
            FLOATS,
            ct.c_uint32,
            FLOATS,
            ct.c_uint32,
            ct.c_float,
        ]
        library.vamp_add_environment.restype = None
        library.vamp_solve.argtypes = [ct.c_void_p, ct.c_uint32, FLOATS, FLOATS, ct.c_uint64]
        library.vamp_solve.restype = ct.c_uint32
        library.vamp_path.argtypes = [ct.c_void_p, FLOATS]
        library.vamp_path.restype = None
        library.vamp_valid.argtypes = [ct.c_void_p, ct.c_uint32, FLOATS]
        library.vamp_valid.restype = ct.c_bool
        library.vamp_spheres.argtypes = [FLOATS, FLOATS]
        library.vamp_spheres.restype = None
        lower = np.array([j["lower"] for j in model["control_joints"]], dtype=np.float32)
        upper = np.array([j["upper"] for j in model["control_joints"]], dtype=np.float32)
        self.starts = np.asarray(cases.start, dtype=np.float32)
        self.goals = np.asarray(cases.goals, dtype=np.float32)
        self.handle = library.vamp_create(
            lower, upper, CONFIG.max_nodes, CONFIG.max_rounds, CONFIG.step_size
        )
        for obstacles in cases.environments:
            scene = sdf.pack_geometry(obstacles)
            library.vamp_add_environment(
                self.handle,
                np.ascontiguousarray(structured_to_unstructured(scene.boxes), dtype=np.float32),
                len(scene.boxes),
                np.ascontiguousarray(structured_to_unstructured(scene.spheres), dtype=np.float32),
                len(scene.spheres),
                np.ascontiguousarray(structured_to_unstructured(scene.cylinders), dtype=np.float32),
                len(scene.cylinders),
                -float(scene.grounds["height"][0]),
            )

    def solve(self, index: int, seed: int) -> int:
        return int(
            self.library.vamp_solve(self.handle, index, self.starts, self.goals[index], seed)
        )

    def path(self, length: int) -> npt.NDArray[np.float64]:
        output = np.empty((length, len(self.starts)), dtype=np.float32)
        self.library.vamp_path(self.handle, output)
        return output.astype(np.float64)

    def valid(self, index: int, configuration: npt.ArrayLike) -> bool:
        return bool(
            self.library.vamp_valid(self.handle, index, np.asarray(configuration, dtype=np.float32))
        )

    def spheres(self, configuration: npt.ArrayLike) -> FloatArray:
        output = np.empty((self.sphere_count, 4), dtype=np.float32)
        self.library.vamp_spheres(np.asarray(configuration, dtype=np.float32), output)
        return output

    def batch_solve(self, batch: Batch) -> Callable[[], int]:
        seeds = np.unique(batch.seeds)
        self.library.vamp_prepare_seeds(self.handle, seeds, len(seeds))

        def solve() -> int:
            return sum(
                self.solve(int(index), int(seed)) >= 2
                for index, seed in zip(batch.ids, batch.seeds, strict=True)
            )

        return solve


def adapt_robot(source: str, robot: str) -> str:
    if robot == "Fetch":
        source = source.replace("0.056925", "0.006925").replace(
            "0.0569249987602234", "0.0069249987602234"
        )
    base = "base_link" if robot == "Fetch" else "panda_link0"
    # Base spheres overlap the floor but still participate in self collision.
    source = re.sub(
        rf"            // {base}\n            if \(sphere_environment_in_collision.*?\n            }}\n",
        "",
        source,
        flags=re.DOTALL,
    )
    source = source.replace("#include <vamp/collision/validity.hh>", '#include "scene.hh"')
    return source.replace(
        "sphere_environment_in_collision(", "benchmark_sphere_environment_in_collision("
    )


def adapt_environment(source: str) -> str:
    return (
        source.replace("#pragma once", '#pragma once\n#include "benchmark_geometry.hh"')
        .replace(
            "        std::vector<Sphere<DataT>> spheres;",
            "        std::shared_ptr<const BenchmarkGeometry> benchmark;\n"
            "        std::vector<Sphere<DataT>> spheres;",
        )
        .replace(
            ": spheres(other.spheres.begin(), other.spheres.end())",
            ": benchmark(other.benchmark)\n"
            "          , spheres(other.spheres.begin(), other.spheres.end())",
        )
    )
