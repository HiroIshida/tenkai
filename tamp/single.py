"""Join independent pick-to-place and place-to-target searches by placement."""

import numpy as np

from tamp import scenes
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
)
from tamp.plan import Plan, valid
from tenkai import IKSolver, Planner, RRTConfig

ANGLES = 9
PLACES = 64
RRT = RRTConfig(max_nodes=512, max_rounds=128, step_size=0.7, goal_bias=0.2)


def solve(robot: Panda, case: int) -> Plan | None:
    rng = np.random.default_rng(400 + case)
    start = scenes.single(case)
    objects: World = [cylinder(*point) for point in start]
    initial = robot.base + objects
    removals = [robot.base + objects[:i] + objects[i + 1 :] for i in range(len(start) - 1)]
    target_yaw = np.linspace(-0.6, 0.6, ANGLES)
    targets = grasp_poses(np.tile(start[-1], (ANGLES, 1)), target_yaw)
    seeds = rng.uniform(robot.ik.lower, robot.ik.upper, (128, 7))
    with robot.ik.solver([initial, *removals]) as ik:
        goals = ik.solve(
            np.tile(targets, (len(start), 1)),
            seeds,
            np.repeat(np.arange(len(start)), ANGLES),
            max_solutions=4,
        )
    feasible = np.array(list(map(len, goals))).reshape(-1, ANGLES).sum(axis=1)
    blocker = int(feasible[1:].argmax())
    if feasible[0] or not feasible[blocker + 1]:
        return None

    xy = rng.uniform([0.32, -0.4], [0.63, 0.4], (512, 2))
    yaw = rng.uniform(-0.75, 0.75, len(xy))
    keep = np.flatnonzero((np.linalg.norm(xy[:, None] - start, axis=2) > 0.08).all(axis=1))[:PLACES]
    xy = xy[keep]
    pickup_yaw = np.linspace(-1.65, 1.65, ANGLES)
    angles = np.r_[pickup_yaw, yaw[keep], target_yaw]
    poses = np.vstack(
        [
            grasp_poses(np.tile(start[blocker], (ANGLES, 1)), pickup_yaw),
            grasp_poses(xy, yaw[keep]),
            targets,
        ]
    )
    bare = removals[blocker]
    static = bare[:-1]
    places = [cylinder(*p) for p in xy]
    lower = robot.low + [obj for i, obj in enumerate(objects[:-1]) if i != blocker]
    empty = [initial, *[static + [p, objects[-1]] for p in places], bare, static]
    loaded = [bare, lower + [objects[-1]], *[lower + [p] for p in places]]
    with robot.ik.solver([bare, static]) as ik:
        grasp = ik.solve(poses[:-ANGLES], seeds, np.zeros(ANGLES + PLACES, int), max_solutions=4)
        grasp.extend(goals[(blocker + 1) * ANGLES : (blocker + 2) * ANGLES])
        q = np.full((len(angles), 4, 7), np.nan)
        for dst, solutions in zip(q, grasp, strict=True):
            dst[: len(solutions)] = solutions
        config, ok = postures(ik, poses, angles, q)

    pick = np.arange(ANGLES)
    place = ANGLES + np.arange(PLACES)
    target = ANGLES + PLACES + pick
    src = np.tile(pick, PLACES)
    dst = np.repeat(place, ANGLES)
    end = np.tile(target, PLACES)
    slot = np.repeat(np.arange(PLACES), ANGLES)
    size = len(slot)
    pre, contact, lift = config.transpose(1, 0, 2)
    with (
        robot.free.planner(empty, config=RRT, problem_count=ANGLES + size, resolution=0.02) as free,
        robot.carry.planner(loaded, config=RRT, problem_count=size, resolution=0.02) as carry,
    ):
        local = np.r_[pick, place, end]
        allowed = ok[local].copy()
        allowed &= clear(
            free, pre[local], contact[local], np.r_[pick * 0, 1 + np.arange(PLACES), 1 + slot]
        )
        allowed &= clear(
            free,
            contact[local],
            lift[local],
            np.where(local < ANGLES + PLACES, PLACES + 1, PLACES + 2),
        )
        allowed &= clear(
            carry, contact[local], lift[local], np.r_[np.ones(ANGLES + PLACES, int), 2 + slot]
        )
        can_pick, can_place, can_take = np.split(allowed, [ANGLES, ANGLES + PLACES])
        travel = cost(
            free,
            np.vstack((np.tile(HOME, (ANGLES, 1)), pre[dst])),
            pre[np.r_[pick, end]],
            np.r_[pick * 0, 1 + slot],
            rng,
        )
        transport = cost(carry, lift[src], lift[dst], slot * 0, rng)
        # A shared placement fixes both the arrangement and the retreat posture.
        left = np.where(can_pick[src] & can_place[slot], travel[src] + transport, np.inf).reshape(
            PLACES, ANGLES
        )
        right = np.where(can_take, travel[ANGLES:], np.inf).reshape(PLACES, ANGLES)
        total = left.min(axis=1) + right.min(axis=1)
        j = int(total.argmin())
        if not np.isfinite(total[j]):
            return None
        i, k = int(left[j].argmin()), int(right[j].argmin())
        paths = [free.path(i), carry.path(j * ANGLES + i), free.path(ANGLES + j * ANGLES + k)]

    plan = Plan(
        np.vstack([start, xy[j]]),
        np.array([blocker, len(start), len(start) - 1]),
        config[[i, place[j], target[k]]],
        paths,
    )
    return plan if valid(robot, plan, objects=[*objects, places[j]]) else None


def postures(ik: IKSolver, poses: Floats, yaw: Floats, q: Floats) -> tuple[Floats, Mask]:
    grasp = q.reshape(-1, 7)
    idx = np.flatnonzero(np.isfinite(grasp[:, 0]))
    rows = idx // 4
    pre, lift = adjacent(poses, yaw, 0.095)
    warm = grasp[idx, None, :].clip(ik.lower, ik.upper)
    near = first(
        ik.solve(
            np.vstack((pre[rows], lift[rows])),
            np.vstack((warm, warm)),
            np.r_[rows * 0, (rows >= PLACES + ANGLES).astype(int)],
            max_solutions=1,
            iterations=16,
        )
    )
    qp, ql = np.full_like(grasp, np.nan), np.full_like(grasp, np.nan)
    qp[idx], ql[idx] = np.split(near, 2)
    length = (
        np.linalg.norm(qp - grasp, axis=1)
        + np.linalg.norm(ql - grasp, axis=1)
        + 0.075 * np.linalg.norm(grasp - HOME, axis=1)
    )
    costs = np.nan_to_num(length, nan=np.inf).reshape(len(yaw), 4)
    ok = costs.min(axis=1) < 2.0
    best = 4 * np.arange(len(yaw)) + costs.argmin(axis=1)
    return np.stack([np.where(ok[:, None], p[best], HOME) for p in (qp, grasp, ql)], axis=1), ok


def clear(planner: Planner, start: Floats, end: Floats, env: Indices) -> Mask:
    q = start[:, None, :] + np.linspace(0, 1, 33)[None, :, None] * (end - start)[:, None, :]
    flags = planner.collisions(q.reshape(-1, 7), np.repeat(env, 33))
    return ~flags.reshape(len(env), -1).any(axis=1)


def cost(
    planner: Planner, start: Floats, end: Floats, env: Indices, rng: np.random.Generator
) -> Floats:
    batch = planner.solve(start, end, env, rng.integers(0, 2**55, len(env), dtype=np.uint64))
    return np.array(
        [item["path_length"] if item["status"] == "success" else np.inf for item in batch]
    )
