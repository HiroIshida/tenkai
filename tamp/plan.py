"""One row per pick or place, ending with a pick of the target."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from tamp.panda import (
    HEIGHT,
    HOME,
    RADIUS,
    TABLE_Z,
    Floats,
    Indices,
    Mask,
    Panda,
    Z,
    cylinder,
    dense,
    tcp,
)
from tenkai import RRTBuild, sdf


@dataclass
class Drawer:
    approach: Floats
    opened: Floats
    serve: Floats
    drop: Floats
    resume: Floats


@dataclass
class Plan:
    xy: Floats
    steps: Indices
    config: Floats  # pregrasp, grasp, lift. A place follows these in reverse.
    paths: list[Floats]
    drawer: Drawer | None = None

    @property
    def start(self) -> Floats:
        return self.xy[: self.steps[-1] + 1]

    def save(self, path: Path) -> None:
        data = {f"p{i}": p for i, p in enumerate(self.paths)}
        if self.drawer is not None:
            data.update(vars(self.drawer))
        np.savez_compressed(
            path, allow_pickle=False, xy=self.xy, steps=self.steps, config=self.config, **data
        )

    @classmethod
    def load(cls, path: Path) -> Self:
        with np.load(path, allow_pickle=False) as data:
            steps = data["steps"]
            drawer = None
            if "opened" in data:
                drawer = Drawer(
                    data["approach"], data["opened"], data["serve"], data["drop"], data["resume"]
                )
            return cls(
                data["xy"],
                steps,
                data["config"],
                [data[f"p{i}"] for i in range(len(steps))],
                drawer,
            )


def valid(
    robot: Panda,
    plan: Plan,
    initial: Floats = HOME,
    *,
    objects: Sequence[sdf.CollisionObject] | None = None,
) -> bool:
    """Check the assembled motions against each actual arrangement at 0.005 rad spacing."""
    if objects is None:
        objects = [cylinder(*point) for point in plan.xy]
    # Both tables share the ground. The lowered surface applies only to lifts and descents.
    geometry = [*robot.base, *robot.low[1:], *objects]
    active = np.ones(len(geometry), dtype=bool)
    split = len(robot.base)
    start = len(geometry) - len(objects)
    active[split:start] = False
    active[start + len(plan.start) :] = False
    empty: list[tuple[Mask, Floats]] = []
    loaded: list[tuple[Mask, Floats]] = []
    lifts = []
    last = initial
    for i, (qs, path, slot) in enumerate(zip(plan.config, plan.paths, plan.steps, strict=True)):
        pickup = i % 2 == 0
        if (
            np.linalg.norm(last - path[0]) > 1e-5
            or np.linalg.norm(path[-1] - qs[0 if pickup else 2]) > 1e-5
        ):
            return False
        last = qs[2 if pickup else 0]
        approach, rise = dense(qs[:2]), dense(qs[1:])
        lifts.append(rise)
        with_object = active.copy()
        with_object[start + slot] = True
        without = active.copy()
        without[start + slot] = False
        if pickup:
            approach = np.vstack([dense(path), approach])
        else:
            loaded.append((without, dense(path)))
        empty.extend([(with_object, approach), (without, rise)])
        lowered = without.copy()
        lowered[1:split] = False
        lowered[split:start] = True
        loaded.append((lowered, rise))
        active = without if pickup else with_object

    points = tcp(np.vstack(lifts))
    nz = np.abs(points[:, 2, 0]).clip(0, 1)
    bottom = points[:, 2, 3] - HEIGHT / 2 * nz - RADIUS * np.sqrt(1 - nz**2)
    contact = np.column_stack([plan.xy[plan.steps], np.full(len(plan.steps), Z)])
    error = np.linalg.norm(tcp(plan.config[:, 1])[:, :3, 3] - contact, axis=1)
    return bool(
        bottom.min() >= TABLE_Z - 0.001
        and error.max() < 0.001
        and clear(robot.free, geometry, empty)
        and clear(robot.carry, geometry, loaded)
    )


def clear(
    model: RRTBuild,
    geometry: Sequence[sdf.CollisionObject],
    motions: list[tuple[Mask, Floats]],
) -> bool:
    masks, paths = zip(*motions)
    with model.checker(sdf.MaskedGeometry(geometry, np.stack(masks))) as checker:
        ids = np.repeat(np.arange(len(paths)), list(map(len, paths)))
        return not checker.collisions(np.vstack(paths), ids).any()
