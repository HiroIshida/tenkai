"""Deterministic layouts for the Panda demos. The last cylinder is the target."""

from itertools import product

import numpy as np

from tamp.panda import Floats, World
from tenkai import sdf

CASES = {"single": 83, "multi": 11, "dense": 173, "random": 163, "drawer": 54}


def single(case: int) -> Floats:
    rng = np.random.default_rng(3000 + case)
    x, y = rng.uniform([0.385, 0.11], [0.45, 0.25])
    points = [[x, y], [x + 0.125, y]]
    for pt in rng.uniform([0.30, -0.38], [0.67, 0.38], (100, 2)):
        if min(np.linalg.norm(points - pt, axis=1)) > 0.09:
            points.append(pt.tolist())
        if len(points) == 5:
            break
    target = points.pop(1)
    rng.shuffle(points)
    return np.array([*points, target])


def multi(case: int) -> tuple[Floats, Floats]:
    rng = np.random.default_rng(case + 1369)
    x = rng.uniform(0.623, 0.663)
    y = rng.uniform(-0.083, 0.083)
    gap = rng.uniform(0.082, 0.092)
    offset = rng.uniform(0.063, 0.070)
    start = np.array(
        [(x - i * gap, y + s * offset) for i in range(4, 0, -1) for s in [-1, 1]] + [(x, y)]
    )
    start[:-1] += rng.uniform(-0.002, 0.002, (8, 2))
    return start, np.array(list(product([0.34, 0.46, 0.58, 0.70], [-0.37, -0.22, 0.22, 0.37])))


def dense(case: int) -> tuple[Floats, Floats]:
    rng = np.random.default_rng(7613 + case)
    # Keep the random stream aligned with the original family of V-shaped layouts.
    _, sy, y, _, _ = rng.uniform(
        [0.859, 0.064, -0.022, 0.0628, 0.021], [0.889, 0.072, 0.022, 0.0656, 0.026]
    )
    x = rng.uniform(0.883, 0.890)
    dist = rng.uniform(0.06245, 0.06355)
    dy = rng.uniform(0.025, 0.0285)
    dx = np.sqrt(dist * dist - dy * dy)
    y *= 0.65
    start = np.array(
        [(x - 0.047 - i * dx, y + s * (sy + i * dy)) for i in range(11, -1, -1) for s in [-1, 1]]
        + [(x, y)]
    )
    start[:-1] += rng.uniform(-0.00037, 0.00037, (24, 2))
    return start, np.array(
        list(product(np.arange(9) * 0.070 + 0.226, [-0.459, -0.293, 0.293, 0.459]))
    )


def scatter(case: int) -> tuple[Floats, Floats]:
    rng = np.random.default_rng(34129 + case)
    goal = rng.uniform([0.742, -0.13], [0.835, 0.13])
    picked = [goal]
    for pt in rng.uniform([0.266, -0.384], [0.861, 0.384], (1000, 2)):
        if np.linalg.norm(picked - pt, axis=1).min() > 0.068:
            picked.append(pt)
            if len(picked) == 30:
                break
    places: list[Floats] = []
    for pt in rng.uniform([0.214, -0.458], [0.764, 0.458], (5000, 2)):
        if np.linalg.norm(np.array(picked + places) - pt, axis=1).min() > 0.073:
            places.append(pt)
            if len(places) == 26:
                break
    return np.vstack([picked[1:], goal]), np.array(places)


type Box = tuple[sdf.Vector3, sdf.Vector3]

FRONT = 0.355
STROKE = 0.380
CLOSED = FRONT + STROKE
HANDLE = 0.133
REACH = 0.114
DOCK = np.array([0.212, -0.460])
BAR = 0.016


def cabinet() -> list[Box]:
    items: list[Box] = [
        ((0.964, 0, 0.507), (0.458, 1.22, 0.26)),
        ((1.155, 0, 0.188), (0.076, 1.22, 0.376)),
        ((0.968, 0, 0.044), (0.468, 0.48, 0.088)),
    ]
    for s in [-1, 1]:
        items.extend(
            [
                ((0.94, s * 0.425, 0.188), (0.452, 0.37, 0.376)),
                ((0.432, s * 0.425, 0.10), (0.564, 0.37, 0.20)),
                ((0.695, s * 0.425, 0.302), (0.046, 0.173, 0.048)),
            ]
        )
    return items


def drawer(x: float, include: bool = True) -> list[Box]:
    items: list[Box] = [
        ((x + 0.19, 0, 0.185), (0.38, 0.464, 0.030)),
        ((x + 0.009, 0, 0.146), (0.018, 0.464, 0.122)),
        ((x + 0.368, 0, 0.211), (0.015, 0.46, 0.022)),
    ]
    for s in [-1, 1]:
        items.extend(
            [
                ((x + 0.19, s * 0.226, 0.211), (0.378, 0.012, 0.022)),
                ((x - REACH / 2, s * 0.09, HANDLE), (REACH, 0.014, 0.022)),
                ((x + 0.208, s * 0.219, 0.144), (0.343, 0.023, 0.054)),
            ]
        )
    if include:
        items.append(((x - REACH, 0, HANDLE), (BAR * 2, 0.196, BAR * 2)))
    return items


def drawer_room(x: float = FRONT, include: bool = True, lowered: bool = False) -> World:
    boxes = cabinet() + drawer(x, include)
    if lowered:
        boxes = [(p[:2] + (p[2] - 0.04,), s) if p[2] in (0.185, 0.10) else (p, s) for p, s in boxes]
    return [sdf.Ground(), *(sdf.Box(p, s) for p, s in boxes)]


def tea(seed: int) -> tuple[Floats, Floats]:
    n = 12
    rng = np.random.default_rng(2900 + seed)
    pts = [rng.uniform([0.628, -0.061], [0.670, 0.061])]
    for v in rng.uniform([0.405, -0.180], [0.676, 0.180], (1500, 2)):
        if np.linalg.norm(np.array(pts) - v, axis=1).min() > 0.073:
            pts.append(v)
            if len(pts) == n:
                break
    assert len(pts) == n
    parks = np.array(
        [
            (x, y * s)
            for y in (0.31, 0.425, 0.535)
            for x in (0.266, 0.392, 0.515, 0.633)
            for s in (-1, 1)
            if np.linalg.norm([x - DOCK[0], y * s - DOCK[1]]) > 0.212
        ]
    )
    return np.roll(pts, -1, axis=0), parks
