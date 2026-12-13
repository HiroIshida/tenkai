"""Interpolate joint paths and carry each cylinder at its grasp transform."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from tamp import scenes
from tamp.panda import RADIUS, Floats, Z, origins
from tamp.plan import Plan


@dataclass
class Motion:
    seconds: float
    path: Floats
    gap: float = 0.04
    held: int | None = None
    slide: int = 0


def motions(plan: Plan) -> Iterator[Motion]:
    if len(plan.start) == 5:
        durations = (
            1.1,
            2.7,
            0.83,
            0.42,
            0.76,
            1.63,
            0.78,
            0.42,
            0.77,
            1.55,
            0.86,
            0.42,
            0.89,
            1.47,
        )
        for action, seconds in zip(sequence(plan), durations, strict=True):
            action.seconds = seconds
            yield action
    else:
        yield from sequence(plan)


def sequence(plan: Plan) -> Iterator[Motion]:
    drawer = plan.drawer
    if drawer is not None:
        yield Motion(0.78, drawer.approach[:1])
        yield Motion(1.21, drawer.approach)
        yield from handle(drawer.opened)
    else:
        yield Motion(1.25, plan.paths[0][:1])

    for i, slot in enumerate(plan.steps[::2]):
        j = 2 * i
        last = j == len(plan.steps) - 1
        yield from pick(plan.paths[j], plan.config[j], slot, initial=i == 0, final=last)
        if not last:
            yield from place(plan.paths[j + 1], plan.config[j + 1], slot)
    if drawer is None:
        yield Motion(1.40, plan.config[-1, 2:], RADIUS, int(plan.steps[-1]))
        return

    yield from place(drawer.serve, drawer.drop, int(plan.steps[-1]))
    yield Motion(0.55, drawer.drop[:1])
    incoming = drawer.resume
    for j in reversed(range(0, len(plan.steps) - 1, 2)):
        slot = int(plan.steps[j])
        yield from pick(incoming, plan.config[j + 1], slot)
        yield from place(plan.paths[j + 1][::-1], plan.config[j], slot)
        incoming = plan.paths[j][::-1]
    yield Motion(1.1, incoming)
    yield from handle(drawer.opened[::-1], opening=False)
    yield Motion(1.1, drawer.approach[::-1])
    yield Motion(1.0, drawer.approach[:1])


def pick(
    path: Floats, config: Floats, slot: int, *, initial: bool = False, final: bool = False
) -> Iterator[Motion]:
    travel = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    yield Motion(max(1.5 if initial else 0.55, 0.54 * travel + 0.11), path)
    yield Motion(0.435, config[:2])
    yield Motion(0.20, config[1:2], RADIUS)
    yield Motion(0.75 if final else 0.45, config[1:], RADIUS, slot)


def place(path: Floats, config: Floats, slot: int) -> Iterator[Motion]:
    travel = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    yield Motion(max(0.75, 0.68 * travel + 0.21), path, RADIUS, slot)
    yield Motion(0.435, config[:0:-1], RADIUS, slot)
    yield Motion(0.20, config[1:2])
    yield Motion(0.425, config[1::-1])


def handle(path: Floats, opening: bool = True) -> Iterator[Motion]:
    start = 9 if opening else 11
    end = start + 38
    yield Motion(0.52, path[: start + 1])
    yield Motion(0.20, path[start : start + 1], scenes.BAR)
    yield Motion(1.34, path[start : end + 1], scenes.BAR, slide=1 if opening else -1)
    yield Motion(0.18, path[end : end + 1])
    yield Motion(0.48, path[end:])


def frames(plan: Plan, fps: int) -> Iterator[Floats]:
    cans = np.tile(np.eye(4), (len(plan.start), 1, 1))
    cans[:, :2, 3] = plan.start
    cans[:, 2, 3] = Z
    tray = np.eye(4)
    if plan.drawer is not None:
        tray[0, 3] = scenes.CLOSED
        cans[:, 0, 3] += scenes.STROKE
    gap = 0.04
    elapsed = 0.0
    emitted = 0
    for action in motions(plan):
        elapsed += action.seconds
        count = round(elapsed * fps) - emitted
        lengths = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(action.path, axis=0), axis=1)])
        held = action.held
        if held is not None:
            _, grip = fk(action.path[0], gap)
            offset = np.linalg.inv(grip) @ cans[held]
        for u in np.linspace(0, 1, count + 1)[1:]:
            ratio = u * u * (3 - 2 * u)
            q = np.array([np.interp(ratio * lengths[-1], lengths, col) for col in action.path.T])
            links, grip = fk(q, gap + (action.gap - gap) * ratio)
            if held is not None:
                cans[held] = grip @ offset
            if action.slide:
                front = grip[0, 3] + scenes.REACH
                # The target stays on the dock while the other cylinders slide back in.
                limit = len(cans) if action.slide > 0 else len(cans) - 1
                cans[:limit, 0, 3] += front - tray[0, 3]
                tray[0, 3] = front
            yield np.stack([*links, *cans, tray, np.eye(4)])
        emitted += count
        gap = action.gap


def fk(q: Floats, gap: float) -> tuple[list[Floats], Floats]:
    transforms = origins()
    pose = np.eye(4)
    links = [pose]
    for joint, angle in zip(transforms[:7], q, strict=True):
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        pose = pose @ joint
        pose[:3, :3] = pose[:3, :3] @ rotation
        links.append(pose)
    hand = pose @ transforms[7] @ transforms[8]
    links.append(hand)
    for sign in (1, -1):
        finger = np.diag([float(sign), sign, 1, 1])
        finger[:3, 3] = [0, sign * gap, 0.0584]
        links.append(hand @ finger)
    return links, hand @ transforms[9]
