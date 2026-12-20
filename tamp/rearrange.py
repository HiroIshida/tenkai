"""Batch local IK first, then connect the surviving action sequences with RRT-Connect."""

import numpy as np
import numpy.typing as npt

from tamp.panda import (
    HOME,
    Floats,
    Indices,
    Mask,
    Panda,
    World,
    adjacent,
    cylinder,
    first,
    grasp_poses,
    tcp,
)
from tamp.plan import Plan, valid
from tamp.search import Grasps, beam
from tenkai import CollisionChecker, RRTConfig, ShortcutConfig, sdf

RRT = RRTConfig(max_nodes=512, max_rounds=128, step_size=0.75, goal_bias=0.45)
SHORTCUT = ShortcutConfig(max_steps=48, max_empty_steps=14, range_ratio=1.0)


def solve(
    robot: Panda, case: str, start: Floats, dest: Floats, seed: int, initial: Floats = HOME
) -> Plan | None:
    rng = np.random.default_rng(seed)
    goal = len(start) - 1
    xy = np.vstack([start, dest])
    objects = [cylinder(*point) for point in xy]
    grasps = options(robot, case, xy, goal, objects, rng)
    candidates = beam(grasps, goal, dest, case)
    if candidates is None:
        return None
    sequences, score = candidates
    slots = grasps.slot[sequences]
    paths, score = connect(robot, case, initial, objects, grasps, sequences, score, rng)
    for row in np.argsort(score):
        if not np.isfinite(score[row]):
            break
        plan = Plan(xy, slots[row], grasps.q[sequences[row]], list(paths[row]))
        if valid(robot, plan, initial, objects=objects):
            return plan
    return None


def options(
    robot: Panda,
    case: str,
    xy: Floats,
    goal: int,
    objects: list[sdf.Cylinder],
    rng: np.random.Generator,
) -> Grasps:
    if case in ("random", "drawer"):
        count, limit, target = 13, 1.85, 0.8
        cutoff = 0.68 if case == "drawer" else 0.41
        fine = np.delete(np.linspace(-limit, limit, 49), np.arange(0, 49, 3))
    else:
        count, limit, target = 9, 1.65, 0.6
        cutoff = 0.34 if case == "multi" else 0.41
        fine = np.delete(np.linspace(-limit, limit, 41), np.arange(0, 41, 5))
    extra = np.flatnonzero(xy[:goal, 0] < cutoff)
    slots = np.r_[np.repeat(np.arange(len(xy)), count), np.repeat(extra, len(fine))]
    yaw = np.tile(np.linspace(-limit, limit, count), len(xy))
    yaw[count * goal : count * (goal + 1)] = np.linspace(-target, target, count)
    yaw = np.r_[yaw, np.tile(fine, len(extra))]
    poses = grasp_poses(xy[slots], yaw)
    with robot.ik.solver(robot.base) as ik:
        seeds = rng.uniform(ik.lower, ik.upper, (256, 7))
        tolerance = 0.001 if case == "multi" else 0.0002
        sols = ik.solve(
            poses,
            seeds,
            slots * 0,
            max_solutions=4,
            position_tolerance=tolerance,
            rotation_tolerance=10 * tolerance,
        )
        rows = np.repeat(np.arange(len(slots)), list(map(len, sols)))
        grasp = np.vstack(sols)
        pre, lift = adjacent(poses[rows], yaw[rows], 0.146 if case == "drawer" else 0.095)
        warm = grasp[:, None, :].clip(ik.lower, ik.upper)
        near = first(
            ik.solve(
                np.vstack((pre, lift)),
                np.vstack((warm, warm)),
                np.zeros(2 * len(warm), int),
                max_solutions=1,
                iterations=16,
                position_tolerance=tolerance,
                rotation_tolerance=10 * tolerance,
            )
        )
    qp, ql = np.split(near, 2)
    keep = np.linalg.norm(qp - grasp, axis=1) + np.linalg.norm(ql - grasp, axis=1) < 1.75
    slot = slots[rows][keep]
    q = np.stack([qp, grasp, ql], axis=1)[keep]
    return contacts(robot, objects, slot, q)


def contacts(robot: Panda, objects: list[sdf.Cylinder], slot: Indices, q: Floats) -> Grasps:
    # Checking each cylinder separately lets the search reuse the results after a move.
    env: list[World] = [robot.base]
    for obj in objects:
        env.append([sdf.Ground(), obj])

    def checks(checker: CollisionChecker, a: Floats, b: Floats) -> Mask:
        u = np.linspace(0, 1, 11)[:, None, None]
        qs = a + (b - a) * u
        flags = checker.collisions(qs.reshape(-1, 7))
        return flags.reshape(len(env), len(u), -1).any(axis=1).T

    with robot.free.checker(env) as free, robot.carry.checker([robot.low, *env[1:]]) as carry:
        approach = checks(free, q[:, 0], q[:, 1])
        up = checks(carry, q[:, 1], q[:, 2])
        lift = checks(free, q[:, 1], q[:, 2])
    feasible = ~(approach[:, 0] | up[:, 0] | lift[:, 0] | approach[np.arange(len(q)), 1 + slot])
    blocks = approach[:, 1:] | up[:, 1:] | lift[:, 1:]
    blocks[np.arange(len(q)), slot] = False
    return Grasps(
        slot[feasible], q[feasible], blocks[feasible].astype(int) @ (1 << np.arange(len(objects)))
    )


def connect(
    robot: Panda,
    case: str,
    initial: Floats,
    objects: list[sdf.Cylinder],
    grasps: Grasps,
    sequences: Indices,
    score: Floats,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.object_], Floats]:
    q = grasps.q
    slots = grasps.slot[sequences]
    count, columns = slots.shape
    full = (1 << (int(slots[0, -1]) + 1)) - 1
    # Picks clear one bit and placements set one bit. Only build duplicate scenes once.
    changes = np.bitwise_xor.accumulate(1 << slots[:, :-1], axis=1)
    occupied = np.column_stack([np.full(count, full), changes ^ full])
    worlds, indices = np.unique(occupied, return_inverse=True)
    indices = indices.reshape(occupied.shape)
    active = np.ones((len(worlds), len(robot.base) + len(objects)), dtype=bool)
    active[:, len(robot.base) :] = worlds[:, None] & (1 << np.arange(len(objects)))
    env = sdf.MaskedGeometry([*robot.base, *objects], active)

    src = np.empty((count, columns, 7))
    dst = np.empty_like(src)
    src[:, 0] = initial
    src[:, 1::2] = q[sequences[:, :-1:2], 2]
    src[:, 2::2] = q[sequences[:, 1::2], 0]
    dst[:, ::2] = q[sequences[:, ::2], 0]
    dst[:, 1::2] = q[sequences[:, 1::2], 2]

    costs = np.zeros_like(sequences, dtype=float)
    paths = np.empty(sequences.shape, dtype=object)
    resolution = 0.015 if case == "multi" else 0.005
    for offset, model in enumerate([robot.free, robot.carry]):
        if offset and columns == 1:
            continue
        ids = indices[:, offset::2].ravel()
        seeds = rng.integers(0, 2**55, len(ids), dtype=np.uint64)
        with model.planner(
            env, config=RRT, problem_count=len(ids), resolution=resolution
        ) as planner:
            planner.solve(
                src[:, offset::2].reshape(-1, 7),
                dst[:, offset::2].reshape(-1, 7),
                ids,
                seeds,
                shortcut=SHORTCUT,
            )
            batch = planner.paths()
        costs[:, offset::2] = distances(batch).reshape(count, -1)
        paths[:, offset::2] = np.fromiter(batch, dtype=object).reshape(count, -1)

    # Replace straight-line estimates with path lengths. Penalize tilted payloads.
    coarse = np.linalg.norm(src - dst, axis=2)
    if case == "multi":
        return paths, score + costs.sum(axis=1) - coarse.sum(axis=1)
    score = (
        score
        - coarse.sum(axis=1)
        - (0.95 * coarse[:, 1::2] + 2.4 * np.maximum(0, coarse[:, 1::2] - 1.8)).sum(axis=1)
    )
    score += costs.sum(axis=1) + 0.95 * costs[:, 1::2].sum(axis=1)
    score += np.max(costs[:, ::2], axis=1) * 0.5 + np.max(costs[:, 1::2], axis=1, initial=0) * 3
    rows = np.flatnonzero(np.isfinite(score))
    if columns > 1 and len(rows):
        carried = paths[rows, 1::2].ravel()
        tilt = np.rad2deg(np.arccos(-np.clip(tcp(np.vstack(list(carried)))[:, 2, 0], -1.0, 1.0)))
        starts = np.cumsum(np.r_[0, list(map(len, carried))][:-1])
        tilts = np.maximum.reduceat(tilt, starts).reshape(len(rows), -1)
        score[rows] += tilts.max(axis=1) * (0.7 if case == "dense" else 1.4)
    return paths, score


def distances(paths: list[Floats]) -> Floats:
    # Group by vertex count so each path keeps its own reduction order.
    groups: dict[int, list[int]] = {}
    for i, path in enumerate(paths):
        if len(path):
            groups.setdefault(len(path), []).append(i)
    lengths = np.full(len(paths), np.inf)
    for indices in groups.values():
        points = np.asarray([paths[i] for i in indices])
        lengths[indices] = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(axis=1)
    return lengths
