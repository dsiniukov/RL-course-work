import numpy as np
import pytest

from problem1_minotaur_maze import (
    ACTIONS,
    Action,
    Maze,
    play,
    solve_discounted,
    solve_finite_horizon,
)


@pytest.mark.parametrize("can_stay", [False, True])
@pytest.mark.parametrize("passes_walls", [False, True])
def test_minotaur_transition_is_a_distribution(can_stay, passes_walls):
    maze = Maze(minotaur_can_stay=can_stay, minotaur_passes_walls=passes_walls)
    np.testing.assert_allclose(maze.minotaur_transition.sum(axis=1), 1.0)
    assert (np.diag(maze.minotaur_transition) > 0).all() == can_stay


def test_walls_block_the_player_but_not_the_minotaur():
    maze = Maze()
    left_of_wall, right_of_wall = maze.index((1, 0)), maze.index((2, 0))
    assert maze.player_next[left_of_wall, ACTIONS.index(Action.RIGHT)] == -1
    assert maze.minotaur_transition[left_of_wall, right_of_wall] > 0
    blocked = Maze(minotaur_passes_walls=False)
    assert blocked.minotaur_transition[left_of_wall, right_of_wall] == 0


def test_shortest_path_from_a_to_b_takes_ten_moves():
    maze = Maze()
    assert maze.distance_to_exit[maze.start] == 10


def test_exit_probability_is_zero_below_the_shortest_path_length():
    maze = Maze()
    values, _ = solve_finite_horizon(maze, 12)
    probs = values[:, maze.start, maze.minotaur_start]
    assert np.all(probs[:10] == 0)
    assert 0 < probs[10] < 1


def test_waiting_once_breaks_parity_with_a_minotaur_that_never_stands_still():
    maze = Maze(minotaur_can_stay=False)
    values, _ = solve_finite_horizon(maze, 20)
    np.testing.assert_allclose(values[11:, maze.start, maze.minotaur_start], 1.0)


def test_a_minotaur_that_can_stand_still_keeps_the_exit_uncertain():
    maze = Maze(minotaur_can_stay=True)
    values, _ = solve_finite_horizon(maze, 20)
    probs = values[:, maze.start, maze.minotaur_start]
    assert np.all(np.diff(probs) >= -1e-12)
    assert probs[20] < 1


def test_reproduces_the_numbers_of_the_original_2018_notebook():
    # The 2018 notebook let walls block the minotaur too; these values come from its output.
    maze = Maze(minotaur_passes_walls=False)
    values, _ = solve_finite_horizon(maze, 15)
    assert values[10, maze.start, maze.minotaur_start] == pytest.approx(0.13458076131)

    maze = Maze(minotaur_can_stay=True, minotaur_passes_walls=False)
    values, _ = solve_finite_horizon(maze, 17)
    probs = values[:, maze.start, maze.minotaur_start]
    assert probs[10] == pytest.approx(0.440500937044526)
    assert probs[17] == pytest.approx(0.7260719642171201)


def test_finite_horizon_games_follow_the_optimal_policy():
    maze = Maze()
    _, policy = solve_finite_horizon(maze, 15)
    rng = np.random.default_rng(0)
    games = [play(maze, policy, rng, horizon=15) for _ in range(200)]
    assert all(g.outcome == "exited" for g in games)  # P(exit) = 1 for T = 15


def test_discounted_value_matches_simulation():
    maze = Maze()
    discount = 1 - 1 / 30
    values, policy = solve_discounted(maze, discount)
    exact = values[maze.start, maze.minotaur_start]
    rng = np.random.default_rng(1)
    n = 4000
    wins = sum(
        play(maze, policy, rng, death_prob=1 - discount).outcome == "exited" for _ in range(n)
    )
    assert wins / n == pytest.approx(exact, abs=4 * np.sqrt(exact * (1 - exact) / n))
