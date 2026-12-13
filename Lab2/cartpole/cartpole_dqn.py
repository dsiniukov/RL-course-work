#!/usr/bin/env python3
"""Deep Q-Network (DQN) for CartPole (EL2805 Lab 2).

The Q-function is approximated by a fully connected network that maps a state to one Q-value per
action. Training uses experience replay and a target network, following Algorithm 1 of the lab
sheet. The course provided the skeleton of this file; the epsilon-greedy policy, the Q-learning
targets, the network/hyper-parameter search and the plots are ours.

Examples::

    python cartpole_dqn.py                              # train until solved (default model)
    python cartpole_dqn.py --hidden 32 --hidden 32 32 --hidden 32 32 32 --no-check-solve
    python cartpole_dqn.py --discount 0.95 --learning-rate 0.001 --memory-size 5000

CartPole-v0 counts as solved once the average score over 100 consecutive episodes reaches 195.
"""

from __future__ import annotations

import argparse
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # silence TensorFlow start-up logging

import gymnasium as gym  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402

SOLVED_SCORE = 195.0
SOLVED_WINDOW = 100


@dataclass(frozen=True)
class Hyperparameters:
    """DQN settings. Values marked *fixed* were not to be changed according to the lab sheet."""

    hidden_layers: tuple[int, ...] = (32, 16)
    discount_factor: float = 0.98
    learning_rate: float = 0.001  # 2018: 0.005
    epsilon: float = 0.02  # fixed
    batch_size: int = 32  # fixed
    memory_size: int = 10_000  # 2018: 1000, too small: the agent forgot how failures look
    train_start: int = 1000  # fixed: replay samples collected before training starts
    target_update_frequency: int = 5  # in episodes


class DQNAgent:
    """DQN agent: online network, target network and a replay memory of fixed size."""

    def __init__(
        self, state_size: int, action_size: int, hp: Hyperparameters, seed: int | None = None
    ) -> None:
        self.state_size = state_size
        self.action_size = action_size
        self.hp = hp
        self.rng = np.random.default_rng(seed)
        self.memory: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(
            maxlen=hp.memory_size
        )
        self.model = self.build_model()
        self.target_model = self.build_model()
        self.update_target_model()

    def build_model(self) -> keras.Model:
        """MLP ``state -> Q(state, .)`` with ReLU hidden layers and a linear output per action."""
        model = keras.Sequential([keras.Input(shape=(self.state_size,))])
        for units in self.hp.hidden_layers:
            model.add(keras.layers.Dense(units, activation="relu", kernel_initializer="he_uniform"))
        model.add(
            keras.layers.Dense(
                self.action_size, activation="linear", kernel_initializer="he_uniform"
            )
        )
        model.compile(
            loss="mse", optimizer=keras.optimizers.Adam(learning_rate=self.hp.learning_rate)
        )
        return model

    def update_target_model(self) -> None:
        """Copy the online weights into the target network (line 14 of Algorithm 1)."""
        self.target_model.set_weights(self.model.get_weights())

    def q_values(self, states: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_on_batch(states))

    def get_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy action with respect to the online network (line 3)."""
        if self.rng.random() < self.hp.epsilon:
            return int(self.rng.integers(self.action_size))
        return int(np.argmax(self.q_values(state[None])[0]))

    def append_sample(
        self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, terminal: bool
    ) -> None:
        """Store a transition, dropping the oldest one when the memory is full (line 5)."""
        self.memory.append((state, action, reward, next_state, terminal))

    def compute_targets(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        terminal: np.ndarray,
    ) -> np.ndarray:
        """Regression targets for a mini-batch (lines 8-10 of Algorithm 1).

        Only the Q-value of the action taken changes, to ``r + discount * max_a' Q_target(s', a')``
        or to ``r`` when ``s'`` is terminal. Hitting the time limit is *not* terminal (the pole is
        still up), so those transitions keep bootstrapping.
        """
        targets = self.q_values(states)
        next_q = np.asarray(self.target_model.predict_on_batch(next_states))
        bootstrap = self.hp.discount_factor * next_q.max(axis=1) * (1.0 - terminal)
        targets[np.arange(len(states)), actions] = rewards + bootstrap
        return targets

    def train_model(self) -> float | None:
        """One gradient step on a uniformly sampled mini-batch (lines 6-12). Returns the loss."""
        if len(self.memory) < self.hp.train_start:
            return None
        idx = self.rng.choice(len(self.memory), size=self.hp.batch_size, replace=False)
        batch = [self.memory[i] for i in idx]
        states, actions, rewards, next_states, terminal = (
            np.array(x) for x in zip(*batch, strict=True)
        )
        targets = self.compute_targets(states, actions, rewards, next_states, terminal)
        return float(self.model.train_on_batch(states, targets))


@dataclass
class TrainingLog:
    label: str
    scores: list[float] = field(default_factory=list)
    max_q_mean: list[float] = field(default_factory=list)  # mean over test states of max_a Q
    solved_at: int | None = None  # last episode of the first 100-episode window averaging >= 195


def collect_test_states(env: gym.Env, n_states: int, seed: int | None = None) -> np.ndarray:
    """States visited by a uniformly random policy, used to track the learned Q-values."""
    env.action_space.seed(seed)
    states = []
    state, _ = env.reset(seed=seed)
    while len(states) < n_states:
        states.append(state)
        state, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            state, _ = env.reset()
    return np.array(states)


def train(
    env: gym.Env,
    agent: DQNAgent,
    episodes: int,
    test_states: np.ndarray,
    *,
    label: str = "",
    check_solve: bool = True,
    seed: int | None = None,
) -> TrainingLog:
    """Run DQN for up to ``episodes`` episodes (Algorithm 1). Stops early once solved if asked."""
    log = TrainingLog(label)
    for episode in range(episodes):
        state, _ = env.reset(seed=seed if episode == 0 else None)
        log.max_q_mean.append(float(agent.q_values(test_states).max(axis=1).mean()))
        score, done = 0.0, False
        while not done:
            action = agent.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.append_sample(state, action, float(reward), next_state, terminated)
            agent.train_model()
            score += float(reward)
            state = next_state
            done = terminated or truncated

        if episode % agent.hp.target_update_frequency == 0:
            agent.update_target_model()
        log.scores.append(score)
        average = float(np.mean(log.scores[-SOLVED_WINDOW:]))
        print(
            f"[{label}] episode {episode:4d}  score {score:5.0f}  avg(100) {average:6.1f}  "
            f"mean max-Q {log.max_q_mean[-1]:7.2f}  memory {len(agent.memory)}"
        )
        if log.solved_at is None and len(log.scores) >= SOLVED_WINDOW and average >= SOLVED_SCORE:
            log.solved_at = episode
            print(
                f"[{label}] solved: average {average:.1f} over episodes "
                f"{episode - SOLVED_WINDOW + 1}-{episode}"
            )
            if check_solve:
                break
    return log


def plot_logs(logs: list[TrainingLog], out_dir: Path, prefix: str = "dqn") -> list[Path]:
    """Score and mean max-Q per episode for every trained configuration."""
    import matplotlib.pyplot as plt

    paths = []
    fig, ax = plt.subplots(figsize=(7, 4))
    for log in logs:
        episodes = np.arange(len(log.scores))
        (line,) = ax.plot(episodes, log.scores, alpha=0.3, lw=0.8)
        window = min(SOLVED_WINDOW, len(log.scores))
        smooth = np.convolve(log.scores, np.ones(window) / window, mode="valid")
        suffix = f" (solved at episode {log.solved_at})" if log.solved_at is not None else ""
        ax.plot(episodes[window - 1 :], smooth, color=line.get_color(), label=log.label + suffix)
    ax.axhline(SOLVED_SCORE, color="black", ls="--", lw=1)
    ax.set_xlabel("episode")
    ax.set_ylabel("score (faint) / 100-episode average")
    ax.set_title("DQN on CartPole")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    paths.append(out_dir / f"{prefix}_scores.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for log in logs:
        ax.plot(log.max_q_mean, label=log.label)
    ax.set_xlabel("episode")
    ax.set_ylabel(r"mean over test states of $\max_a Q(s, a)$")
    ax.set_title("Learned Q-values")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    paths.append(out_dir / f"{prefix}_q_values.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> None:
    defaults = Hyperparameters()
    parser = argparse.ArgumentParser(
        description="Train a DQN agent on CartPole.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--hidden",
        type=int,
        nargs="+",
        action="append",
        metavar="UNITS",
        help="hidden layer sizes of one network; repeat the flag to compare several networks "
        f"(default: {' '.join(map(str, defaults.hidden_layers))})",
    )
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--discount", type=float, default=defaults.discount_factor)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--memory-size", type=int, default=defaults.memory_size)
    parser.add_argument(
        "--target-update",
        type=int,
        default=defaults.target_update_frequency,
        help="episodes between target-network updates",
    )
    parser.add_argument(
        "--no-check-solve",
        dest="check_solve",
        action="store_false",
        help="keep training after the solved criterion is met",
    )
    parser.add_argument("--env", default="CartPole-v0", help="Gymnasium environment id")
    parser.add_argument("--test-states", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true", help="show the cart-pole animation")
    parser.add_argument("--prefix", default="dqn", help="file-name prefix of the figures")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    topologies = args.hidden or [list(defaults.hidden_layers)]
    env = gym.make(args.env, render_mode="human" if args.render else None)
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    test_states = collect_test_states(env, args.test_states, seed=args.seed)

    logs = []
    for topology in topologies:
        label = "x".join(map(str, topology))
        keras.utils.set_random_seed(args.seed)  # same initial conditions for every network
        hp = Hyperparameters(
            hidden_layers=tuple(topology),
            discount_factor=args.discount,
            learning_rate=args.learning_rate,
            memory_size=args.memory_size,
            target_update_frequency=args.target_update,
        )
        print(f"=== network {label}: {hp}")
        agent = DQNAgent(state_size, action_size, hp, seed=args.seed)
        agent.model.summary()
        logs.append(
            train(
                env,
                agent,
                args.episodes,
                test_states,
                label=label,
                check_solve=args.check_solve,
                seed=args.seed,
            )
        )
    env.close()

    for path in plot_logs(logs, args.out, args.prefix):
        print(f"saved {path}")


if __name__ == "__main__":
    main()
