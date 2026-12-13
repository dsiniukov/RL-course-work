"""Problem 2 - Robbing Banks (EL2805 Lab 1, bonus problem).

You start in Bank 1 while the police starts at the police station (PS) of a 6x3 city with a bank
in each corner. Each step you move up/down/left/right or stay. Being in a bank without the police
there pays 10 SEK; getting caught costs 50 SEK and resets the game (you back to Bank 1, police back
to PS). The police chases you randomly:

* same row:     it moves up, down or towards you (prob. 1/3 each),
* same column:  it moves left, right or towards you (prob. 1/3 each),
* otherwise:    it moves towards you horizontally or vertically (prob. 1/2 each),

restricted to moves that stay in the city. Rewards are discounted by ``lambda`` in (0, 1).

The MDP is solved with vectorised value iteration for a range of discount factors.
Run ``python problem2_robbing_banks.py --help`` for options. Figures are written to ``figures/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

Cell = tuple[int, int]  # (x, y): column, row; y grows downwards

WIDTH, HEIGHT = 6, 3
BANKS: tuple[Cell, ...] = ((0, 0), (5, 0), (0, 2), (5, 2))
START: Cell = (0, 0)  # Bank 1
POLICE_STATION: Cell = (2, 1)
BANK_REWARD = 10.0
CAUGHT_REWARD = -50.0

# (name, (dx, dy)); the order defines the action indices.
ACTIONS: tuple[tuple[str, Cell], ...] = (
    ("stay", (0, 0)),
    ("up", (0, -1)),
    ("down", (0, 1)),
    ("left", (-1, 0)),
    ("right", (1, 0)),
)


class City:
    """Tabular model of the city: ``P[a, s, s']`` transition probabilities, ``R[a, s]`` rewards.

    A state is ``s = player * n_cells + police`` with cells indexed ``y * WIDTH + x``. Being caught
    is not a state of its own: the transition goes straight back to the initial state.
    """

    def __init__(self, width: int = WIDTH, height: int = HEIGHT) -> None:
        self.width, self.height = width, height
        self.n_cells = width * height
        self.n_states = self.n_cells**2
        self.initial_state = self.state(START, POLICE_STATION)

        n_actions, n_states = len(ACTIONS), self.n_states
        self.P = np.zeros((n_actions, n_states, n_states))
        self.R = np.zeros((n_actions, n_states))
        self.valid = np.zeros((n_actions, n_states), dtype=bool)

        for player in self.cells():
            for police in self.cells():
                s = self.state(player, police)
                if player == police:
                    # Unreachable (caught states reset immediately); make it a harmless reset.
                    self.valid[0, s] = True
                    self.P[0, s, self.initial_state] = 1.0
                    continue
                police_next = self.police_moves(player, police)
                for a, (_, (dx, dy)) in enumerate(ACTIONS):
                    player_next = (player[0] + dx, player[1] + dy)
                    if not self.inside(player_next):
                        continue
                    self.valid[a, s] = True
                    prob = 1.0 / len(police_next)
                    for police_new in police_next:
                        if player_next == police_new:
                            self.R[a, s] += prob * CAUGHT_REWARD
                            self.P[a, s, self.initial_state] += prob
                        else:
                            self.R[a, s] += prob * (BANK_REWARD if player_next in BANKS else 0.0)
                            self.P[a, s, self.state(player_next, police_new)] += prob

    def cells(self) -> list[Cell]:
        return [(x, y) for y in range(self.height) for x in range(self.width)]

    def inside(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def state(self, player: Cell, police: Cell) -> int:
        to_index = lambda c: c[1] * self.width + c[0]  # noqa: E731
        return to_index(player) * self.n_cells + to_index(police)

    def police_moves(self, player: Cell, police: Cell) -> list[Cell]:
        """Equally likely next police positions, following the rules of the lab sheet."""
        dx = int(np.sign(player[0] - police[0]))
        dy = int(np.sign(player[1] - police[1]))
        if dx == 0 and dy == 0:
            raise ValueError("the police has already caught the robber")
        if dy == 0:  # same row: anything except moving away horizontally
            moves = [(0, -1), (0, 1), (dx, 0)]
        elif dx == 0:  # same column: anything except moving away vertically
            moves = [(-1, 0), (1, 0), (0, dy)]
        else:  # diagonal: one of the two moves that get closer
            moves = [(dx, 0), (0, dy)]
        targets = [(police[0] + mx, police[1] + my) for mx, my in moves]
        return [t for t in targets if self.inside(t)]


def value_iteration(
    city: City, discount: float, tol: float = 1e-8, max_iter: int = 100_000
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Solve ``V(s) = max_a R(s, a) + discount * sum_s' P(s'|s, a) V(s')``.

    Returns the value function, a greedy policy (action index per state) and the value of the
    initial state after every iteration (to plot convergence).
    """
    values = np.zeros(city.n_states)
    history = [values[city.initial_state]]
    for _ in range(max_iter):
        q = city.R + discount * city.P @ values  # (n_actions, n_states)
        q[~city.valid] = -np.inf
        new_values = q.max(axis=0)
        history.append(new_values[city.initial_state])
        converged = np.max(np.abs(new_values - values)) < tol
        values = new_values
        if converged:
            break
    q = city.R + discount * city.P @ values
    q[~city.valid] = -np.inf
    return values, q.argmax(axis=0), history


def simulate(
    city: City, policy: np.ndarray, steps: int, rng: np.random.Generator
) -> tuple[float, int]:
    """Follow ``policy`` for ``steps`` steps; return the mean reward per step and #arrests."""
    player, police = START, POLICE_STATION
    total, arrests = 0.0, 0
    for _ in range(steps):
        _, (dx, dy) = ACTIONS[policy[city.state(player, police)]]
        police_next = city.police_moves(player, police)
        player = (player[0] + dx, player[1] + dy)
        police = police_next[rng.integers(len(police_next))]
        if player == police:
            total += CAUGHT_REWARD
            arrests += 1
            player, police = START, POLICE_STATION
        elif player in BANKS:
            total += BANK_REWARD
    return total / steps, arrests


ARROW_STYLE = {"head_width": 0.15, "length_includes_head": True}


# -- plotting -----------------------------------------------------------------------------------


def plot_value_vs_discount(discounts: np.ndarray, values: np.ndarray, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(discounts, values, "o-", ms=3)
    ax.set_yscale("log")
    ax.set_xlabel(r"discount factor $\lambda$")
    ax.set_ylabel(r"$V^*(s_0)$  [SEK]")
    ax.set_title("Optimal value of the initial state")
    ax.grid(True, which="both", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_convergence(histories: dict[float, list[float]], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4))
    for discount, history in histories.items():
        ax.plot(history, label=rf"$\lambda$ = {discount:g}")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("value-iteration sweep")
    ax.set_ylabel(r"$V(s_0)$  [SEK]")
    ax.set_title("Value iteration convergence")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_policies(city: City, policies: dict[float, np.ndarray], police: Cell, path: Path) -> None:
    """Optimal action in every cell for a fixed police position, one panel per discount factor.

    Arrows that differ from the first (most myopic) panel are drawn in red.
    """
    import matplotlib.pyplot as plt

    reference = next(iter(policies.values()))
    fig, axes = plt.subplots(1, len(policies), figsize=(4.2 * len(policies), 2.6))
    for ax, (discount, policy) in zip(np.atleast_1d(axes), policies.items(), strict=True):
        ax.set_xlim(0, city.width)
        ax.set_ylim(city.height, 0)
        ax.set_aspect("equal")
        ax.set_xticks(range(city.width + 1))
        ax.set_yticks(range(city.height + 1))
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        ax.grid(True, color="#c8d3e6")
        for bx, by in BANKS:
            ax.add_patch(plt.Rectangle((bx, by), 1, 1, color="gold", alpha=0.35))
        ax.add_patch(plt.Rectangle(police, 1, 1, color="tab:blue", alpha=0.35))
        for player in city.cells():
            if player == police:
                continue
            s = city.state(player, police)
            _, (dx, dy) = ACTIONS[policy[s]]
            color = "black" if policy[s] == reference[s] else "tab:red"
            x, y = player[0] + 0.5, player[1] + 0.5
            if (dx, dy) == (0, 0):
                ax.plot(x, y, "o", color=color)
            else:
                ax.arrow(
                    x - 0.25 * dx, y - 0.25 * dy, 0.4 * dx, 0.4 * dy, **ARROW_STYLE, color=color
                )
        ax.set_title(rf"$\lambda$ = {discount:g}")
    fig.suptitle(f"Optimal policy with the police (blue) at {police}; banks in gold")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# -- command line -------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--discounts",
        type=float,
        nargs="+",
        default=[0.1, 0.5, 0.7, 0.9, 0.99],
        help="discount factors to report and plot convergence for",
    )
    parser.add_argument(
        "--policy-discounts",
        type=float,
        nargs="+",
        default=[0.1, 0.7, 0.9],
        help="discount factors whose policies are drawn",
    )
    parser.add_argument(
        "--police",
        type=int,
        nargs=2,
        default=[0, 1],
        metavar=("X", "Y"),
        help="police position used for the policy plot (default: between Bank 1 and Bank 2)",
    )
    parser.add_argument("--tol", type=float, default=1e-8, help="value-iteration tolerance")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    city = City()
    sweep = np.round(np.arange(0.01, 1.0, 0.01), 2)
    initial_values = [value_iteration(city, d, args.tol)[0][city.initial_state] for d in sweep]
    plot_value_vs_discount(sweep, np.array(initial_values), args.out / "problem2_value.png")

    histories = {}
    rng = np.random.default_rng(0)
    for discount in args.discounts:
        values, policy, histories[discount] = value_iteration(city, discount, args.tol)
        reward_rate, arrests = simulate(city, policy, 10_000, rng)
        print(
            f"lambda = {discount:<4g} V*(s0) = {values[city.initial_state]:9.3f} SEK   "
            f"sweeps = {len(histories[discount]) - 1:4d}   "
            f"10 000-step simulation: {reward_rate:5.2f} SEK/step, {arrests} arrests"
        )
    plot_convergence(histories, args.out / "problem2_convergence.png")

    policies = {d: value_iteration(city, d, args.tol)[1] for d in args.policy_discounts}
    plot_policies(city, policies, tuple(args.police), args.out / "problem2_policy.png")
    print(f"figures saved to {args.out}/")


if __name__ == "__main__":
    main()
