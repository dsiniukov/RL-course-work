import numpy as np
import pytest

from problem2_robbing_banks import ACTIONS, CAUGHT_REWARD, City, value_iteration


@pytest.fixture(scope="module")
def city():
    return City()


@pytest.mark.parametrize(
    ("player", "police", "expected"),
    [
        ((0, 1), (3, 1), {(3, 0), (3, 2), (2, 1)}),  # same row: up, down or towards
        ((2, 0), (2, 2), {(1, 2), (3, 2), (2, 1)}),  # same column: left, right or towards
        ((0, 0), (3, 2), {(2, 2), (3, 1)}),  # diagonal: the two moves that get closer
        ((0, 0), (5, 0), {(5, 1), (4, 0)}),  # moves leaving the city are dropped
    ],
)
def test_police_follows_the_rules_of_the_lab_sheet(city, player, police, expected):
    moves = city.police_moves(player, police)
    assert set(moves) == expected
    assert len(moves) == len(expected)


def test_transitions_are_distributions(city):
    totals = city.P.sum(axis=2)
    np.testing.assert_allclose(totals[city.valid], 1.0)
    assert np.all(totals[~city.valid] == 0)


def test_all_three_police_moves_are_used(city):
    # Regression: the 2018 version only read two of three successor states.
    s = city.state((0, 1), (3, 1))
    row = city.P[0, s]  # stay
    assert np.count_nonzero(row) == 3
    np.testing.assert_allclose(row[row > 0], 1 / 3)


def test_getting_caught_costs_50_and_resets_the_game(city):
    s = city.state((1, 1), (3, 1))  # police on the right; it moves to (3, 0), (3, 2) or (2, 1)
    right = [name for name, _ in ACTIONS].index("right")  # into (2, 1)
    assert city.R[right, s] == pytest.approx(CAUGHT_REWARD / 3)
    assert city.P[right, s, city.initial_state] == pytest.approx(1 / 3)


@pytest.mark.parametrize("discount", [0.1, 0.5, 0.9])
def test_value_iteration_solves_the_bellman_equation(city, discount):
    values, policy, _ = value_iteration(city, discount, tol=1e-11)
    q = city.R + discount * city.P @ values
    q[~city.valid] = -np.inf
    np.testing.assert_allclose(q.max(axis=0), values, atol=1e-9)
    assert city.valid[policy, np.arange(city.n_states)].all()


def test_value_grows_with_the_discount_factor(city):
    initial = [value_iteration(city, d)[0][city.initial_state] for d in (0.1, 0.5, 0.9)]
    assert initial == sorted(initial)
    assert initial[0] > 10  # robbing Bank 1 again right away is already worth 10 SEK
