import numpy as np
import pytest

from problem3_bank_robbing_reloaded import (
    ACTIONS,
    BANK,
    BANK_REWARD,
    CAUGHT_REWARD,
    Town,
    evaluate_policy,
    q_learning,
    sarsa,
    solve_with_model,
)


@pytest.fixture(scope="module")
def town():
    return Town()


@pytest.fixture(scope="module")
def q_star(town):
    return solve_with_model(town)


def test_police_never_stands_still(town):
    for cell, moves in enumerate(town.police_moves):
        assert cell not in moves
        assert 2 <= len(moves) <= 4


def test_illegal_actions_are_masked(town):
    names = [name for name, _ in ACTIONS]
    corner = town.index((0, 0))
    legal = {names[a] for a in town.player_actions[corner]}
    assert legal == {"stay", "down", "right"}
    s = town.state(corner, town.index((3, 3)))
    assert town.valid[s].sum() == 3


def test_rewards(town):
    bank, other = town.index(BANK), town.index((3, 3))
    assert town.reward[town.state(bank, other)] == BANK_REWARD
    assert town.reward[town.state(bank, bank)] == CAUGHT_REWARD
    assert town.reward[town.state(other, bank)] == 0


def test_optimal_policy_is_worth_its_value(town, q_star):
    v_pi = evaluate_policy(town, q_star.argmax(axis=1))
    np.testing.assert_allclose(v_pi, q_star.max(axis=1), atol=1e-9)


def test_q_learning_converges_to_the_optimal_value(town, q_star):
    result = q_learning(town, 500_000, seed=0)
    v_star = q_star[town.initial_state].max()
    assert result.initial_values[-1] == pytest.approx(v_star, abs=0.05)
    assert np.isneginf(result.q[~town.valid]).all()


def test_sarsa_learns_a_positive_value_below_the_optimum(town, q_star):
    result = sarsa(town, 300_000, epsilon=0.1, seed=0)
    v_star = q_star[town.initial_state].max()
    assert 0 < result.initial_values[-1] < v_star + 0.1
