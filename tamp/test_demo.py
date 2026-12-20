from pathlib import Path

import numpy as np
import pytest

from tamp import scenes
from tamp.motion import frames, motions
from tamp.panda import HOME, Z, tcp
from tamp.plan import Plan
from tamp.rearrange import distances
from tamp.search import Grasps, beam, required_slots

EXAMPLES = Path(__file__).with_name("examples")


@pytest.mark.parametrize("scene", scenes.CASES)
def test_recorded_grasps_and_paths_meet(scene: str, tmp_path: Path) -> None:
    plan = Plan.load(EXAMPLES / f"{scene}.npz")
    plan.save(tmp_path / "plan.npz")
    replay = Plan.load(tmp_path / "plan.npz")
    expected = np.column_stack([plan.xy[plan.steps], np.full(len(plan.steps), Z)])
    np.testing.assert_allclose(tcp(replay.config[:, 1])[:, :3, 3], expected, atol=0.001)
    actions = list(motions(replay))
    np.testing.assert_allclose(actions[0].path[0], HOME, atol=1e-5)
    for prev, next_action in zip(actions, actions[1:]):
        np.testing.assert_allclose(prev.path[-1], next_action.path[0], atol=1e-5)


@pytest.mark.parametrize(
    "scene,count,moves", [("single", 5, 1), ("multi", 9, 8), ("dense", 25, 24), ("random", 30, 13)]
)
def test_tabletop_replay_parks_blockers_and_lifts_target(
    scene: str, count: int, moves: int
) -> None:
    plan = Plan.load(EXAMPLES / f"{scene}.npz")
    assert len(plan.start) == count
    assert len(np.unique(plan.steps[:-1:2])) == moves
    assert len(np.unique(plan.steps[1::2])) == moves
    expected = np.column_stack([plan.start, np.full(count, Z)])
    expected[plan.steps[:-1:2], :2] = plan.xy[plan.steps[1::2]]
    expected[-1, 2] += 0.095
    final = list(frames(plan, 10))[-1]
    np.testing.assert_allclose(final[11:-2, :3, 3], expected, atol=0.001)


def test_drawer_returns_blockers_and_delivers_target() -> None:
    plan = Plan.load(EXAMPLES / "drawer.npz")
    playback = list(frames(plan, 10))
    assert min(frame[-2, 0, 3] for frame in playback) == pytest.approx(scenes.FRONT, abs=0.001)
    np.testing.assert_allclose(playback[-1][11:-3], playback[0][11:-3], atol=0.001)
    np.testing.assert_allclose(playback[-1][-3, :3, 3], [*scenes.DOCK, Z], atol=0.001)
    np.testing.assert_allclose(playback[-1][-2:], playback[0][-2:], atol=0.001)


def test_blocker_search_prefers_one_removal_and_rejects_cycles() -> None:
    slots = np.array([0, 1, 2, 3, 3])
    assert required_slots(slots, np.array([0, 0, 1, 4, 2]), 3) == 0b1010
    assert required_slots(slots, np.array([2, 1, 0, 1, 2]), 3) == 0


def test_search_reserves_access_to_target_after_parking() -> None:
    # Both parking slots are free, but the nearer one blocks the target.
    q = np.tile(HOME, (4, 3, 1))
    q[3, :, 0] += 0.5
    grasps = Grasps(np.arange(4), q, np.array([0, 0b0101, 0, 0]))
    result = beam(grasps, 1, np.array([[0.45, 0.2], [0.45, -0.2]]), "random")
    assert result is not None
    np.testing.assert_array_equal(result[0], [[0, 3, 1]])


def test_search_keeps_space_for_later_moves_with_width_one() -> None:
    # Parking at 3 first prevents both other placements.
    q = np.tile(HOME, (6, 3, 1))
    q[4:, :, 0] += np.array([[0.25], [0.5]])
    grasps = Grasps(np.arange(6), q, np.array([0, 1, 2, 0, 8, 8]))
    result = beam(grasps, 2, np.tile([0.86, 0.45], (3, 1)), "random", width=1)
    assert result is not None
    np.testing.assert_array_equal(result[0], [[0, 4, 1, 3, 2]])
    np.testing.assert_array_equal(result[1], [0.25 * 2.95])


def test_search_rejects_parking_that_blocks_both_target_approaches() -> None:
    # Each slot leaves one approach open, but using both makes the target unreachable.
    grasps = Grasps(
        np.array([0, 1, 2, 2, 3, 4]),
        np.tile(HOME, (6, 3, 1)),
        np.array([0, 1, 0b01010, 0b10010, 0, 0]),
    )
    assert beam(grasps, 2, np.zeros((2, 2)), "random") is None


def test_search_ranks_twelve_placements_before_merging_duplicate_slots() -> None:
    q = np.tile(HOME, (15, 3, 1))
    q[2:, :, 0] += np.arange(1, 14)[:, None] / 16
    grasps = Grasps(np.repeat(np.arange(4), [1, 1, 12, 1]), q, np.array([0, 1] + [0] * 13))
    result = beam(grasps, 1, np.zeros((2, 2)), "multi")
    assert result is not None
    np.testing.assert_array_equal(result[0], [[0, 2, 1]])
    np.testing.assert_array_equal(result[1], [0.125])


def test_search_returns_best_direct_grasp_without_parking() -> None:
    q = np.tile(HOME, (2, 3, 1))
    q[0, 1, 0] += 0.5
    grasps = Grasps(np.zeros(2, dtype=int), q[:, ::-1], np.zeros(2, dtype=int))
    result = beam(grasps, 0, np.empty((0, 2)), "random")
    assert result is not None
    np.testing.assert_array_equal(result[0], [[1]])
    np.testing.assert_array_equal(result[1], [0.0])


def test_batched_path_costs_preserve_order_and_failed_paths() -> None:
    paths = Plan.load(EXAMPLES / "random.npz").paths
    paths[2] = np.empty((0, 7))
    paths[5] = HOME[None]
    expected = [
        np.linalg.norm(np.diff(p, axis=0), axis=1).sum() if len(p) else np.inf for p in paths
    ]
    np.testing.assert_array_equal(distances(paths), expected)
