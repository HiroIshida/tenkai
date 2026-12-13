"""Solve a Panda task and save its joint paths for replay."""

import argparse
from time import perf_counter

from tamp import drawer, rearrange, scenes, single
from tamp.panda import OUTPUT, Panda, build
from tamp.plan import Plan


def solve(robot: Panda, scene: str, case: int) -> Plan | None:
    match scene:
        case "single":
            return single.solve(robot, case)
        case "multi":
            return rearrange.solve(robot, scene, *scenes.multi(case), 132 + case)
        case "dense":
            return rearrange.solve(robot, scene, *scenes.dense(case), 403 + case)
        case "random":
            return rearrange.solve(robot, scene, *scenes.scatter(case), 1934 + case)
        case "drawer":
            return drawer.solve(robot, case)
        case _:
            raise ValueError(scene)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=scenes.CASES, nargs="?", default="single")
    parser.add_argument("--case", type=int, help="Layout number (defaults to the filmed example)")
    args = parser.parse_args()
    scene = args.scene
    case = scenes.CASES[scene] if args.case is None else args.case
    if case < 0:
        parser.error("--case must be non-negative")
    robot = build(scene)
    start = perf_counter()
    plan = solve(robot, scene, case)
    elapsed = perf_counter() - start
    if plan is None:
        raise SystemExit(f"No plan for {scene} case {case}")
    output = OUTPUT / f"{scene}-{case}.npz"
    plan.save(output)
    print(
        f"{scene} {case} | {len(plan.start)} objects | {len(plan.steps) // 2} relocations | {elapsed * 1e3:.1f} ms"
    )
    print(output)


if __name__ == "__main__":
    main()
