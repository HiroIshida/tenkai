"""Search over occupancy bit masks. A slot is an initial or parking position."""

import ctypes as ct
import hashlib
import os
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tamp.panda import HOME, OUTPUT, Floats, Indices


@dataclass
class Grasps:
    slot: Indices
    q: Floats
    blocks: Indices


def beam(
    grasps: Grasps, goal: int, dest: Floats, case: str, width: int = 64
) -> tuple[Indices, Floats] | None:
    slots = goal + 1 + len(dest)
    slot, blocks = grasps.slot, grasps.blocks
    if not 0 <= goal < slots <= 63 or width < 1:
        raise ValueError("Beam search needs 1 to 63 slots and positive width")
    if dest.shape != (len(dest), 2):
        raise ValueError("Expected a pair of coordinates per parking slot")
    if slot.ndim != 1 or blocks.shape != slot.shape or grasps.q.shape != (len(slot), 3, 7):
        raise ValueError("Expected one slot, blocker mask and three Panda poses per grasp")
    if np.any(slot < 0) or np.any(slot >= slots):
        raise ValueError("Grasp slot outside the layout")

    required = (2 << goal) - 1
    if case in ("random", "drawer"):
        required = required_slots(slot, blocks, goal)
        if not required:
            return None
    sequences = np.empty(width * (2 * goal + 1), dtype=np.int64)
    scores = np.empty(width)
    columns = ct.c_int()
    count = build_search().beam(
        len(slot),
        np.ascontiguousarray(slot),
        np.ascontiguousarray(grasps.q),
        np.ascontiguousarray(blocks),
        goal,
        required,
        HOME,
        np.ascontiguousarray(dest),
        case.encode(),
        width,
        sequences,
        scores,
        ct.byref(columns),
    )
    if count < 0:
        raise MemoryError("Cannot allocate beam search states")
    if not count:
        return None
    return sequences[: count * columns.value].reshape(count, columns.value), scores[:count]


def required_slots(slot: Indices, blocks: Indices, goal: int) -> int:
    # Equal-size alternatives can give different upper bounds. Preserve set iteration order.
    initial = (2 << goal) - 1
    blockers: list[set[int]] = [set() for _ in range(goal + 1)]
    for s, mask in zip(slot.tolist(), blocks.tolist(), strict=True):
        if s <= goal and not mask & (1 << goal):
            blockers[s].add(mask & initial)
    offsets = [0]
    deps: list[int] = []
    for choices in blockers:
        minimal: list[int] = []
        for m in sorted(choices, key=int.bit_count):
            if not any(m & b == b for b in minimal):
                minimal.append(m)
        deps.extend(minimal)
        offsets.append(len(deps))
    mask = build_search().required_slots(
        goal, np.asarray(offsets, dtype=np.int64), np.asarray(deps, dtype=np.int64)
    )
    if mask < 0:
        raise MemoryError("Cannot allocate blocker search states")
    return int(mask)


@cache
def build_search() -> ct.CDLL:
    source = Path(__file__).with_name("beam.cpp")
    command = [
        os.environ.get("CXX", "c++"),
        "-std=c++20",
        "-O3",
        "-ffp-contract=off",
        "-fno-math-errno",
        "-shared",
        "-fPIC",
    ]
    digest = hashlib.sha256(source.read_bytes() + repr(command).encode()).hexdigest()[:16]
    directory = OUTPUT / "build"
    library = directory / f"beam-{digest}.so"
    if not library.exists():
        directory.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=directory) as tmp:
            path = Path(tmp) / library.name
            subprocess.run([*command, source, "-o", path], check=True)
            path.replace(library)
    lib = ct.CDLL(str(library))
    indices = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.required_slots.argtypes = [ct.c_int, indices, indices]
    lib.required_slots.restype = ct.c_int64
    lib.beam.argtypes = [
        ct.c_int,
        indices,
        doubles,
        indices,
        ct.c_int,
        ct.c_int64,
        doubles,
        doubles,
        ct.c_char_p,
        ct.c_int,
        indices,
        doubles,
        ct.POINTER(ct.c_int),
    ]
    lib.beam.restype = ct.c_int
    return lib
