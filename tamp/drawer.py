"""Open a drawer, clear a path, deliver the target, then reverse the clearing motions."""

import numpy as np
from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

from tamp import rearrange, scenes
from tamp.panda import HOME, Floats, Panda, World, cylinder, dense, first, tcp
from tamp.plan import Drawer, Plan
from tamp.rearrange import RRT, SHORTCUT, distance
from tenkai import RRTBuild, sdf


def solve(robot: Panda, case: int) -> Plan | None:
    start, places = scenes.tea(case)
    rng = np.random.default_rng(251)
    pulls = pull(robot, start)
    if not len(pulls):
        return None
    closed = scenes.drawer_room(scenes.CLOSED) + [cylinder(u + scenes.STROKE, v) for u, v in start]
    arrivals = routes(robot.free, closed, HOME, pulls[:, 0], rng)
    reachable = [i for i, p in enumerate(arrivals) if len(p)]
    if not reachable:
        return None
    idx = reachable[13 % len(reachable)]
    opened = pulls[idx]
    plan = rearrange.solve(robot, "drawer", start, places, 128, opened[-1])
    if plan is None:
        return None
    delivery = serve(robot, plan, rng)
    if delivery is None:
        return None
    plan.drawer = Drawer(arrivals[idx], opened, *delivery)
    return plan


def pull(robot: Panda, start: Floats) -> Floats:
    quat = (
        Rotation.from_euler("z", np.array([[np.pi / 2], [-np.pi / 2]]))
        * Rotation.from_euler("x", np.pi)
    ).as_quat()
    aim = np.column_stack([np.tile([scenes.CLOSED - scenes.REACH, 0, scenes.HANDLE], (2, 1)), quat])
    random = np.random.default_rng(13)
    pull_environments: list[World] = [scenes.drawer_room(scenes.CLOSED, False), [sdf.Ground()]]
    with robot.ik.solver(pull_environments) as ik:
        solutions = ik.solve(
            aim,
            random.uniform(ik.lower, ik.upper, (1024, 7)),
            [0, 0],
            max_solutions=32,
            position_tolerance=2e-5,
            rotation_tolerance=2e-4,
        )
        traj = np.vstack(solutions)[:, None, :].astype(float)
        aim = np.repeat(aim, list(map(len, solutions)), axis=0)

        def extend(poses: Floats, T: Floats) -> tuple[Floats, Floats]:
            sols = ik.solve(
                T,
                poses[:, -1:, :].clip(ik.lower, ik.upper),
                np.ones(len(T), int),
                max_solutions=1,
                position_tolerance=0.00001,
                rotation_tolerance=0.00012,
            )
            q = first(sols)
            keep = np.linalg.norm(q - poses[:, -1], axis=1) < 0.38
            return np.concatenate((poses[keep], q[keep, None]), 1), T[keep]

        for z in np.linspace(0.02, 0.18, 9):
            aim[:, 2] = scenes.HANDLE + z
            traj, aim = extend(traj, aim)
        traj = traj[:, ::-1]
        aim[:, 2] = scenes.HANDLE
        for s in np.linspace(0, scenes.STROKE, 39)[1:]:
            aim[:, 0] = scenes.CLOSED - scenes.REACH - s
            traj, aim = extend(traj, aim)
        for z in np.linspace(0.02, 0.22, 11):
            aim[:, 2] = scenes.HANDLE + z
            traj, aim = extend(traj, aim)

    pos = scenes.CLOSED - np.clip(np.arange(traj.shape[1]) - 9, 0, 38) * 0.01
    environments = [
        scenes.drawer_room(x, False) + [cylinder(u + x - scenes.FRONT, v) for u, v in start]
        for x in pos
    ]
    with robot.free.planner(environments) as pl:
        blocked = pl.collisions(
            traj.reshape(-1, 7), np.tile(np.arange(len(pos)), len(traj))
        ).reshape(traj.shape[:2])
    traj = traj[~blocked.any(axis=1)]
    score = (
        np.linalg.norm(traj[:, 0] - HOME, axis=1)
        + np.linalg.norm(traj[:, -1] - HOME, axis=1)
        + np.linalg.norm(np.diff(traj, axis=1), axis=2).sum(1)
    )
    return np.asarray(traj[np.argsort(score)])


def routes(
    model: RRTBuild, env: World, src: Floats, dst: Floats, rng: np.random.Generator
) -> list[Floats]:
    x, y = np.broadcast_arrays(src, dst)
    ids = np.zeros(len(x), dtype=int)
    with model.planner(env, config=RRT, problem_count=len(ids), resolution=0.005) as pl:
        pl.solve(
            x,
            y,
            ids,
            rng.integers(0, 2**55, len(x), dtype=np.uint64),
            shortcut=SHORTCUT,
        )
        return pl.paths()


def serve(
    robot: Panda, plan: Plan, rng: np.random.Generator
) -> tuple[Floats, Floats, Floats] | None:
    present = np.vstack([np.delete(plan.start, plan.steps[::2], axis=0), plan.xy[plan.steps[1::2]]])
    objects = [cylinder(*pt) for pt in np.vstack([scenes.DOCK, present])]
    poses = rearrange.options(
        robot, "drawer", np.stack([scenes.DOCK, plan.start[-1]]), 1, objects, rng
    )
    drop = poses.q[(poses.slot == 0) & (poses.blocks == 0)]
    if not len(drop):
        return None
    target = plan.config[-1, -1]
    back = plan.config[-2, 0] if len(plan.steps) > 1 else plan.paths[0][0]
    paths = routes(robot.carry, [*robot.base, *objects[1:]], target, drop[:, 2], rng)
    ret = routes(robot.free, [*robot.base, *objects], drop[:, 0], back, rng)
    feasible = [i for i, (f, g) in enumerate(zip(paths, ret, strict=True)) if len(f) and len(g)]
    if not feasible:
        return None
    pieces = [paths[i] for i in feasible]
    src = np.vstack([p[:-1] for p in pieces])
    dst = np.vstack([p[1:] for p in pieces])
    samples = src[:, None] + np.linspace(0, 1, 16)[None, :, None] * (dst - src)[:, None]
    tilt = np.rad2deg(np.arccos(np.clip(-tcp(samples.reshape(-1, 7))[:, 2, 0], -1, 1)))
    starts = np.cumsum([0] + [16 * (len(p) - 1) for p in pieces[:-1]])
    cost = np.array(
        [distance(paths[i]) * 2 + distance(ret[i]) for i in feasible]
    ) + 0.45 * np.maximum.reduceat(tilt, starts)
    for i in np.asarray(feasible)[cost.argsort()]:
        with robot.carry.planner([*robot.low, *objects[1:]]) as planner:
            qs = dense(drop[i, 1:])
            if planner.collisions(qs, np.zeros(len(qs), int)).any():
                continue
        with robot.free.planner([*robot.base, *objects]) as planner:
            qs = dense(drop[i, :2])
            if planner.collisions(qs, np.zeros(len(qs), int)).any():
                continue
        return paths[i], drop[i], ret[i]
    return None
