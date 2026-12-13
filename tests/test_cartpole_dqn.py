"""Smoke tests for Lab 2. Skipped when the deep-learning dependencies are not installed."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("keras")

import gymnasium as gym  # noqa: E402

from cartpole_dqn import DQNAgent, Hyperparameters, collect_test_states, train  # noqa: E402


@pytest.fixture
def agent():
    hp = Hyperparameters(hidden_layers=(8, 8), batch_size=4, train_start=4, memory_size=50)
    return DQNAgent(state_size=4, action_size=2, hp=hp, seed=0)


def test_network_layout(agent):
    dense = agent.model.layers
    assert [layer.units for layer in dense] == [8, 8, 2]
    assert [layer.activation.__name__ for layer in dense] == ["relu", "relu", "linear"]


def test_targets_bootstrap_only_on_non_terminal_transitions(agent):
    rng = np.random.default_rng(0)
    states, next_states = rng.normal(size=(2, 3, 4))
    actions, rewards = np.array([0, 1, 1]), np.array([1.0, 1.0, 0.0])
    terminal = np.array([False, False, True])

    targets = agent.compute_targets(states, actions, rewards, next_states, terminal)
    q = agent.q_values(states)
    next_max = agent.target_model.predict_on_batch(next_states).max(axis=1)
    gamma = agent.hp.discount_factor

    np.testing.assert_allclose(targets[[0, 1], actions[:2]], 1.0 + gamma * next_max[:2], rtol=1e-6)
    assert targets[2, 1] == 0.0  # terminal: reward only
    np.testing.assert_allclose(targets[[0, 1, 2], 1 - actions], q[[0, 1, 2], 1 - actions])


def test_training_runs_end_to_end(agent):
    env = gym.make("CartPole-v1")
    test_states = collect_test_states(env, 20, seed=0)
    log = train(env, agent, episodes=3, test_states=test_states, label="smoke", seed=0)
    env.close()
    assert len(log.scores) == len(log.max_q_mean) == 3
    assert agent.train_model() is not None  # memory is past train_start
