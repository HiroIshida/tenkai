"""One experience guides independent ERT-Connect searches in a batch."""

import numpy as np
import pytest
from test_rrt import binding as binding
from test_rrt import compiled as compiled

from tenkai import ERTConfig, RRTBuild, RRTConfig, ShortcutConfig, sdf


@pytest.mark.parametrize(
    "minimum,maximum,eps",
    [(-0.1, 0.1, 1), (0.3, 0.2, 1), (0, 1.1, 1), (0, 1, -1), (0, 1, float("nan"))],
)
def test_invalid_ert_config(minimum: float, maximum: float, eps: float) -> None:
    with pytest.raises(ValueError):
        ERTConfig(minimum, maximum, eps)


def test_one_finite_experience_in_control_order(binding: RRTBuild) -> None:
    with binding.planner([]) as planner:
        inputs = ([[0, 0]], [[1, 1]], [0], [123])
        for path in ([], [[0, 0]], [[0], [1]], [[[0, 0], [1, 1]]], [[0, 1e50], [1, 1]]):
            with pytest.raises(ValueError, match="experience"):
                planner.solve(*inputs, experience=np.asarray(path))
        with pytest.raises(ValueError, match="experience"):
            planner.solve(*inputs, ert=ERTConfig())


def test_shared_experience_and_phase_increments(binding: RRTBuild) -> None:
    experience = np.linspace([-1.0, 0.25], [1.0, -0.25], 101)[:, ::-1]
    with binding.planner([[], []], problem_count=2) as planner:
        inputs = ([[0, 0]] * 2, [[1, 1]] * 2, [1, 0], [42, 43])
        planner.solve(*inputs, experience=experience)
        for path, env in zip(planner.paths(), [1, 0], strict=True):
            np.testing.assert_array_equal(path[:-2], experience.astype(np.float32))
            np.testing.assert_array_equal(path[-2:], [[5, 10], [5, env]])
        planner.solve(*inputs, experience=experience[:3], ert=ERTConfig(0.25, 0.5, 0.125))
        np.testing.assert_array_equal(planner.path(0)[-2:], [[1, 2], [0.125, 1]])


@pytest.mark.gpu
def test_mapping_preserves_shape_and_clips_to_limits(compiled: RRTBuild) -> None:
    t = np.linspace(0, 1, 101)[:, None]
    experience = np.hstack([t - 0.5, 3 * t * (1 - t)])
    original = experience.copy()
    starts = np.array([[-0.5, 0], [-0.75, 0.75], [-0.25, -0.25]])
    goals = np.array([[0.5, 0], [0.75, 0.25], [0.25, 0.5]])
    with compiled.planner([], config=RRTConfig(max_nodes=2), problem_count=3, batch_size=1) as p:
        inputs = (starts, goals, [0] * 3, [42] * 3)
        results = p.solve(*inputs, experience=experience)
        assert results == [{"status": "success", "nodes": 2, "rounds": 0, "path_length": 101}] * 3
        for path, start, goal in zip(p.paths(), starts, goals, strict=True):
            expected = original + (1 - t) * (start - original[0]) + t * (goal - original[-1])
            np.testing.assert_allclose(path, np.clip(expected, -1, 1), atol=2e-7)
            np.testing.assert_array_equal(path[[0, -1]], [start, goal])
        np.testing.assert_array_equal(experience, original)
        assert all(r["status"] == "node_limit" for r in p.solve(*inputs))
        p.solve(*inputs, experience=-experience[::2])
        np.testing.assert_allclose(p.path(0)[:, 1], -original[::2, 1], atol=2e-7)


@pytest.mark.gpu
@pytest.mark.parametrize("edges", [1, 30, 31, 32, 61, 67])
def test_collision_inside_any_edge_blocks_reuse(compiled: RRTBuild, edges: int) -> None:
    start, goal = [0, -0.75], [0, 0.75]
    obstacles = [sdf.Sphere((0, 0, 0), 0.01)]
    with compiled.planner(obstacles, config=RRTConfig(max_nodes=2), resolution=0.125) as p:
        for edge in range(edges):
            experience = [start] * (edge + 1) + [goal] * (edges - edge)
            result = p.solve([start], [goal], [0], [0], experience=experience)[0]
            assert result["status"] == "node_limit", edge


@pytest.mark.gpu
def test_seeded_selection_across_multiple_groups_of_nodes(compiled: RRTBuild) -> None:
    start, goal = [0, -0.75], [0, 0.75]
    obstacles = [sdf.Sphere((0, 0, 0), 0.1)]
    config = RRTConfig(max_nodes=70, max_rounds=128)
    with compiled.planner(obstacles, config=config, problem_count=3, resolution=0.005) as p:
        results = p.solve(
            [start] * 3,
            [goal] * 3,
            [0] * 3,
            [0, 1, 2],
            experience=np.linspace(start, goal, 65),
            ert=ERTConfig(eps=0),
        )
        assert all(r["status"] == "node_limit" for r in results)
        assert [r["rounds"] for r in results] == [78, 81, 90]


@pytest.mark.gpu
def test_repaired_segments_interpolate_the_endpoint_shift(compiled: RRTBuild) -> None:
    experience = np.array([[0, -0.75], [0.125, -0.25], [0.125, 0.25], [0, 0.75]])
    obstacles = [sdf.Sphere((0, 0, 0), 0.1)]
    config = RRTConfig(max_nodes=3, max_rounds=1)
    with compiled.planner(obstacles, config=config, problem_count=2, resolution=0.005) as p:
        results = p.solve(
            [experience[0]] * 2, [experience[-1]] * 2, [0, 0], [0, 1], experience=experience
        )
        assert results == [{"status": "success", "nodes": 3, "rounds": 1, "path_length": 4}] * 2
        first, second = p.paths()
        # The two seeds expand to phases 1 and 2 respectively.
        np.testing.assert_allclose(first[2] - experience[2], (first[1] - experience[1]) / 2)
        np.testing.assert_allclose(second[1] - experience[1], (second[2] - experience[2]) / 2)


@pytest.mark.gpu
@pytest.mark.parametrize("shortcut", [None, ShortcutConfig()])
def test_search_repairs_blocked_experience_across_workers(
    compiled: RRTBuild, shortcut: ShortcutConfig | None
) -> None:
    count = 128
    start = [0, -0.75]
    goal = [0, 0.75]
    experience = np.linspace(start, goal, 4)
    environments = [[], [sdf.Sphere((0, 0, 0), 0.1)]]
    ids = np.arange(count) % 2
    inputs = ([start] * count, [goal] * count, ids, np.arange(count))
    batches = []
    for workers in (None, 3):
        with compiled.planner(
            environments,
            problem_count=count,
            batch_size=workers,
            config=RRTConfig(max_nodes=128, max_rounds=128),
            resolution=0.005,
        ) as planner:
            results = planner.solve(*inputs, experience=experience, shortcut=shortcut)
            paths = planner.paths()
            batches.append((results, [path.tolist() for path in paths]))
            for result, path, env in zip(results, paths, ids, strict=True):
                assert result["status"] == "success"
                assert result["path_length"] == len(path)
                assert (result["rounds"] > 0) == bool(env)
                np.testing.assert_array_equal(path[[0, -1]], [start, goal])
                assert np.all(np.abs(path) <= 1)
                if env:
                    samples = np.linspace(path[:-1], path[1:], 501)
                    assert np.linalg.norm(samples, axis=2).min() > 0.1499
    assert batches[0] == batches[1]


@pytest.mark.gpu
def test_ert_limits_and_endpoint_statuses(compiled: RRTBuild) -> None:
    config = RRTConfig(max_nodes=4, max_rounds=3)
    start, goal, center = [0, -0.75], [0, 0.75], [0.0, 0.0]
    obstacles = [sdf.Sphere((0, 0, 0), 0.1)]
    with compiled.planner(obstacles, problem_count=4, config=config) as planner:
        results = planner.solve(
            [start, center, start, goal],
            [goal, goal, center, goal],
            [0] * 4,
            [0] * 4,
            experience=[start, goal],
        )
        assert [r["status"] for r in results] == [
            "round_limit",
            "invalid_start",
            "invalid_goal",
            "success",
        ]
        assert results[0]["rounds"] == 3
        assert [len(path) for path in planner.paths()] == [0, 0, 0, 1]
        np.testing.assert_array_equal(planner.path(3), [goal])

    with compiled.planner(obstacles, config=config) as planner:
        result = planner.solve(
            [start], [goal], [0], [0], experience=np.linspace(start, goal, 21), ert=ERTConfig(eps=0)
        )[0]
        assert result == {"status": "node_limit", "nodes": 4, "rounds": 2, "path_length": 0}
