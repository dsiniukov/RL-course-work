"""Problem 3 - Bank Robbing (Reloaded): Q-learning and SARSA (EL2805 Lab 1).

A 4x4 town: you start at ``A = (0, 0)``, the bank is at ``B = (1, 1)`` and the police starts in
the opposite corner ``(3, 3)``. The police walks uniformly at random (up/down/left/right, never
standing still). Every step spent in the bank pays 1 SEK; being in the same cell as the police
costs 10 SEK. The robber does not know the model and must learn from experience (discount 0.8).

(a) Q-learning with uniformly random exploration and step size ``1 / n(s, a)^(2/3)``.
(b) SARSA with epsilon-greedy exploration for several values of epsilon.

Because the model *is* known to us, :func:`solve_with_model` computes the exact ``Q*`` so the
learned values can be checked against the ground truth.

Run ``python problem3_bank_robbing_reloaded.py --help`` for options. Figures go to ``figures/``.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Cell = tuple[int, int]  # (x, y): column, row; y grows downwards

SIZE = 4
START: Cell = (0, 0)
BANK: Cell = (1, 1)
POLICE_START: Cell = (3, 3)
BANK_REWARD = 1.0
CAUGHT_REWARD = -10.0
DISCOUNT = 0.8
STEP_SIZE_EXPONENT = 2 / 3

# (name, (dx, dy)); the order defines the action indices.
ACTIONS: tuple[tuple[str, Cell], ...] = (
    ("stay", (0, 0)),
    ("up", (0, -1)),
    ("down", (0, 1)),
    ("left", (-1, 0)),
    ("right", (1, 0)),
)
N_ACTIONS = len(ACTIONS)


class Town:
    """Lookup tables for the town. States are ``s = player * n_cells + police``."""

    def __init__(self, size: int = SIZE) -> None:
        self.size = size
        self.n_cells = size * size
        self.n_states = self.n_cells**2
        self.initial_state = self.state(self.index(START), self.index(POLICE_START))

        # next_cell[c][a] = cell reached from c with action a, or None if it leaves the town.
        self.next_cell: list[list[int | None]] = [
            [self._shift(c, delta) for _, delta in ACTIONS] for c in range(self.n_cells)
        ]
        self.player_actions = [
            [a for a, nxt in enumerate(row) if nxt is not None] for row in self.next_cell
        ]
        self.police_moves = [
            [
                nxt
                for (_, delta), nxt in zip(ACTIONS, row, strict=True)
                if delta != (0, 0) and nxt is not None
            ]
            for row in self.next_cell
        ]
        bank = self.index(BANK)
        self.reward = [
            CAUGHT_REWARD if p == q else BANK_REWARD if p == bank else 0.0
            for p in range(self.n_cells)
            for q in range(self.n_cells)
        ]  # reward[s'] collected when arriving in state s'
        self.valid = np.zeros((self.n_states, N_ACTIONS), dtype=bool)
        for s in range(self.n_states):
            self.valid[s, self.player_actions[s // self.n_cells]] = True

    def index(self, cell: Cell) -> int:
        return cell[1] * self.size + cell[0]

    def state(self, player: int, police: int) -> int:
        return player * self.n_cells + police

    def _shift(self, c: int, delta: Cell) -> int | None:
        x, y = c % self.size + delta[0], c // self.size + delta[1]
        return self.index((x, y)) if 0 <= x < self.size and 0 <= y < self.size else None


def _bellman(town: Town, v: np.ndarray, discount: float) -> np.ndarray:
    """``Q(s, a) = E[r(s') + discount * v(s')]`` under the true model (``-inf`` if illegal)."""
    n = town.n_cells
    q = np.full((town.n_states, N_ACTIONS), -np.inf)
    for s in range(town.n_states):
        player, police = divmod(s, n)
        moves = town.police_moves[police]
        for a in town.player_actions[player]:
            targets = [town.next_cell[player][a] * n + q_next for q_next in moves]
            q[s, a] = np.mean([town.reward[t] + discount * v[t] for t in targets])
    return q


def solve_with_model(town: Town, discount: float = DISCOUNT, tol: float = 1e-12) -> np.ndarray:
    """Exact ``Q*`` by value iteration on the (normally unknown) model; ``-inf`` if illegal."""
    v = np.zeros(town.n_states)
    while True:
        q = _bellman(town, v, discount)
        new_v = q.max(axis=1)
        if np.max(np.abs(new_v - v)) < tol:
            return q
        v = new_v


def evaluate_policy(
    town: Town, policy: np.ndarray, discount: float = DISCOUNT, tol: float = 1e-12
) -> np.ndarray:
    """Exact value ``V^pi`` of a deterministic policy (action index per state) under the model."""
    v = np.zeros(town.n_states)
    rows = np.arange(town.n_states)
    while True:
        new_v = _bellman(town, v, discount)[rows, policy]
        if np.max(np.abs(new_v - v)) < tol:
            return new_v
        v = new_v


@dataclass
class LearningResult:
    q: np.ndarray  # learned Q-values, -inf for illegal actions
    steps: np.ndarray  # step numbers at which the initial-state value was logged
    initial_values: np.ndarray  # max_a Q(s0, a) at those steps


def _learn(
    town: Town,
    n_steps: int,
    *,
    epsilon: float | None,
    discount: float,
    seed: int,
    log_every: int,
) -> LearningResult:
    """Shared loop. ``epsilon=None``: Q-learning with uniform exploration; else on-policy SARSA.

    Written with plain Python lists because the loop runs ~10^7 times and per-element NumPy
    indexing would be several times slower.
    """
    rand = random.Random(seed).random
    n = town.n_cells
    q = [[0.0 if ok else -math.inf for ok in row] for row in town.valid]
    visits = [[0] * N_ACTIONS for _ in range(town.n_states)]
    next_cell, player_actions, police_moves = town.next_cell, town.player_actions, town.police_moves
    reward, s0 = town.reward, town.initial_state

    def behaviour(s: int) -> int:
        actions = player_actions[s // n]
        if epsilon is None or rand() < epsilon:
            return actions[int(rand() * len(actions))]
        row = q[s]
        best = max(row)
        ties = [a for a in actions if row[a] == best]
        return ties[int(rand() * len(ties))]

    log_steps, log_values = [0], [0.0]
    s = s0
    a = behaviour(s)
    for step in range(1, n_steps + 1):
        player, police = divmod(s, n)
        moves = police_moves[police]
        s_next = next_cell[player][a] * n + moves[int(rand() * len(moves))]
        r = reward[s_next]
        a_next = behaviour(s_next)

        if epsilon is None:  # Q-learning: bootstrap on the best legal action
            target = r + discount * max(q[s_next])
        else:  # SARSA: bootstrap on the action actually taken next
            target = r + discount * q[s_next][a_next]
        count = visits[s][a] = visits[s][a] + 1
        q[s][a] += (target - q[s][a]) / count**STEP_SIZE_EXPONENT

        s, a = s_next, a_next
        if step % log_every == 0:
            log_steps.append(step)
            log_values.append(max(q[s0]))
    return LearningResult(np.array(q), np.array(log_steps), np.array(log_values))


def q_learning(
    town: Town, n_steps: int, *, discount: float = DISCOUNT, seed: int = 0, log_every: int = 1000
) -> LearningResult:
    """Off-policy Q-learning, exploring legal actions uniformly at random."""
    return _learn(town, n_steps, epsilon=None, discount=discount, seed=seed, log_every=log_every)


def sarsa(
    town: Town,
    n_steps: int,
    epsilon: float,
    *,
    discount: float = DISCOUNT,
    seed: int = 0,
    log_every: int = 1000,
) -> LearningResult:
    """On-policy SARSA with a fixed epsilon-greedy policy (random tie-breaking)."""
    return _learn(town, n_steps, epsilon=epsilon, discount=discount, seed=seed, log_every=log_every)


# -- plotting -----------------------------------------------------------------------------------


def plot_learning_curves(
    results: dict[str, LearningResult], v_star: float, title: str, path: Path
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4))
    for label, result in results.items():
        ax.plot(result.steps, result.initial_values, label=label, lw=1.2)
    ax.axhline(v_star, color="black", ls="--", lw=1, label=rf"$V^*(s_0)$ = {v_star:.3f} (exact)")
    ax.set_xscale("symlog", linthresh=1e4)
    ax.set_xlim(0, max(r.steps[-1] for r in results.values()))
    ax.set_xlabel("step (linear up to 10^4, logarithmic after)")
    ax.set_ylabel(r"$\max_a Q(s_0, a)$")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# -- command line -------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--q-steps", type=int, default=10_000_000, help="Q-learning steps (a)")
    parser.add_argument("--sarsa-steps", type=int, default=2_000_000, help="SARSA steps (b)")
    parser.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.2, 0.3, 0.5],
        help="exploration rates for SARSA (b)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    town = Town()
    q_star = solve_with_model(town)
    v_star = q_star[town.initial_state].max()
    print(f"exact (model-based) V*(s0) = {v_star:.4f}")

    log_every = max(1, args.q_steps // 5000)
    result = q_learning(town, args.q_steps, seed=args.seed, log_every=log_every)
    greedy_value = evaluate_policy(town, result.q.argmax(axis=1))[town.initial_state]
    print(
        f"(a) Q-learning, {args.q_steps:,} steps: learned max_a Q(s0, a) = "
        f"{result.initial_values[-1]:.4f}; its greedy policy is worth {greedy_value:.4f} exactly"
    )
    plot_learning_curves(
        {"Q-learning (uniform exploration)": result},
        v_star,
        "Q-learning: value of the initial state",
        args.out / "problem3_qlearning.png",
    )

    sarsa_results = {}
    log_every = max(1, args.sarsa_steps // 5000)
    for epsilon in args.epsilons:
        res = sarsa(town, args.sarsa_steps, epsilon, seed=args.seed, log_every=log_every)
        sarsa_results[rf"SARSA $\varepsilon$ = {epsilon:g}"] = res
        print(
            f"(b) SARSA eps = {epsilon:<4g} {args.sarsa_steps:,} steps: "
            f"max_a Q(s0, a) = {res.initial_values[-1]:.4f}"
        )
    plot_learning_curves(
        sarsa_results,
        v_star,
        r"SARSA: value of the initial state for different $\varepsilon$",
        args.out / "problem3_sarsa.png",
    )
    print(f"figures saved to {args.out}/")


if __name__ == "__main__":
    main()
