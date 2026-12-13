"""One row per pick or place, ending with a pick of the target."""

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
    Panda,
    World,
    Z,
    cylinder,
    dense,
    tcp,
)
from tenkai import RRTBuild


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


def valid(robot: Panda, plan: Plan, initial: Floats = HOME) -> bool:
    """Check the assembled motions against each actual arrangement at 0.005 rad spacing."""
    occupied = set(range(len(plan.start)))
    objects = [cylinder(*point) for point in plan.xy]
    empty: list[tuple[World, Floats]] = []
    loaded: list[tuple[World, Floats]] = []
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
        if pickup:
            empty.append(
                (
                    robot.base + [objects[j] for j in sorted(occupied)],
                    np.vstack([dense(path), approach]),
                )
            )
            occupied.remove(int(slot))
        else:
            loaded.append((robot.base + [objects[j] for j in sorted(occupied)], dense(path)))
            occupied.add(int(slot))
            empty.append((robot.base + [objects[j] for j in sorted(occupied)], approach))
        others: World = [objects[j] for j in sorted(occupied - {int(slot)})]
        empty.append((robot.base + others, rise))
        loaded.append((robot.low + others, rise))

    points = tcp(np.vstack(lifts))
    nz = np.abs(points[:, 2, 0]).clip(0, 1)
    bottom = points[:, 2, 3] - HEIGHT / 2 * nz - RADIUS * np.sqrt(1 - nz**2)
    contact = np.column_stack([plan.xy[plan.steps], np.full(len(plan.steps), Z)])
    error = np.linalg.norm(tcp(plan.config[:, 1])[:, :3, 3] - contact, axis=1)
    return bool(
        bottom.min() >= TABLE_Z - 0.001
        and error.max() < 0.001
        and clear(robot.free, empty)
        and clear(robot.carry, loaded)
    )


def clear(model: RRTBuild, motions: list[tuple[World, Floats]]) -> bool:
    worlds, paths = zip(*motions)
    with model.planner(worlds) as planner:
        ids = np.repeat(np.arange(len(paths)), list(map(len, paths)))
        return not planner.collisions(np.vstack(paths), ids).any()
