"""Find several collision-free Panda configurations for each grasp pose."""

from pathlib import Path

import numpy as np

from tenkai import build_ik, sdf
from tenkai.utils import detect_backend

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    robot = ROOT / "assets/panda"
    backend = detect_backend()
    solver = build_ik(
        robot / "panda.urdf",
        robot / "collision.yaml",
        ROOT / "artifacts/ik-example" / backend,
        link="panda_grasptarget",
        backend=backend,
    )
    targets = [
        [0.43, 0.0, 0.51, 1, 0, 0, 0],
        [0.50, 0.2, 0.35, 1, 0, 0, 0],
    ]
    obstacles: list[sdf.CollisionObject] = [
        sdf.Ground(),
        sdf.Box(center=(0.4, -0.3, 0.3), size=(0.2, 0.2, 0.6)),
    ]
    rng = np.random.default_rng(42)
    initial = rng.uniform(solver.lower, solver.upper, (128, len(solver.joint_names)))
    solutions = solver.solve(targets, initial, obstacles, [0, 0], max_solutions=8)

    print(" ".join(solver.joint_names))
    for i, q in enumerate(solutions):
        print(f"Target {i} — {len(q)} solutions")
        print(np.round(q, 4))


if __name__ == "__main__":
    main()
