"""Problem 1 - The Maze and the Random Minotaur (EL2805 Lab 1).

You enter the maze at ``A`` while the minotaur enters at the exit ``B``. The minotaur performs a
uniform random walk that stays inside the grid and *passes through walls*; you cannot. Each step
you observe both positions and choose to move up/down/left/right or to stand still. If both end up
in the same cell you are eaten.

(b) Finite horizon ``T``: maximise the probability of reaching ``B`` alive within ``T`` steps.
    Solved exactly by backward induction (dynamic programming).
(c) Geometrically distributed life with mean 30: maximise the probability of getting out alive.
    Equivalent to an infinite-horizon discounted MDP with ``gamma = 1 - 1/30``, solved by value
    iteration and checked by simulating 10 000 games.

Run ``python problem1_minotaur_maze.py --help`` for options. Figures are written to ``figures/``.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

Cell = tuple[int, int]  # (x, y): column, row; y grows downwards


class Action(Enum):
    """One-step moves. The value is the ``(dx, dy)`` displacement."""

    STAY = (0, 0)
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)


ACTIONS = list(Action)
MOVES = [a for a in Action if a is not Action.STAY]

# Walls of Figure 1 in the lab sheet, as pairs of neighbouring cells separated by a wall.
DEFAULT_WALLS: frozenset[frozenset[Cell]] = frozenset(
    frozenset(pair)
    for pair in [
        ((1, 0), (2, 0)), ((1, 1), (2, 1)), ((1, 2), (2, 2)),  # | between columns 1-2, rows 0-2
        ((3, 1), (4, 1)), ((3, 2), (4, 2)),  # | between columns 3-4, rows 1-2
        ((4, 1), (4, 2)), ((5, 1), (5, 2)),  # _ below row 1, columns 4-5
        ((1, 3), (1, 4)), ((2, 3), (2, 4)), ((3, 3), (3, 4)), ((4, 3), (4, 4)),  # _ below row 3
        ((3, 4), (4, 4)),  # | between columns 3-4, row 4
    ]
)  # fmt: skip


class Maze:
    """The maze of Figure 1 together with the minotaur's random-walk model.

    Cells are indexed ``i = y * width + x``. A state is a pair ``(player, minotaur)`` of cell
    indices, so value functions and policies are ``(n_cells, n_cells)`` arrays.

    Args:
        minotaur_can_stay: allow the minotaur to stand still (question (b), second part).
        minotaur_passes_walls: the lab sheet says the minotaur walks through walls. Set to
            ``False`` to reproduce the original 2018 notebook, where walls also blocked it.
    """

    def __init__(
        self,
        width: int = 6,
        height: int = 5,
        start: Cell = (0, 0),
        exit_cell: Cell = (4, 4),
        minotaur_start: Cell = (4, 4),
        walls: frozenset[frozenset[Cell]] = DEFAULT_WALLS,
        *,
        minotaur_can_stay: bool = False,
        minotaur_passes_walls: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.walls = walls
        self.minotaur_can_stay = minotaur_can_stay
        self.minotaur_passes_walls = minotaur_passes_walls
        self.n_cells = width * height
        self.start = self.index(start)
        self.exit = self.index(exit_cell)
        self.minotaur_start = self.index(minotaur_start)

        # player_next[i, a]: cell reached from cell i with action a, or -1 if the move is blocked.
        self.player_next = np.full((self.n_cells, len(ACTIONS)), -1, dtype=int)
        for i in range(self.n_cells):
            for a, action in enumerate(ACTIONS):
                j = self.neighbour(i, action, through_walls=False)
                if j is not None:
                    self.player_next[i, a] = j

        # minotaur_transition[j, k] = P(minotaur moves from cell j to cell k).
        moves = ACTIONS if minotaur_can_stay else MOVES
        self.minotaur_transition = np.zeros((self.n_cells, self.n_cells))
        for j in range(self.n_cells):
            targets = [self.neighbour(j, a, through_walls=minotaur_passes_walls) for a in moves]
            targets = [k for k in targets if k is not None]
            self.minotaur_transition[j, targets] = 1.0 / len(targets)

        self.distance_to_exit = self._player_distances(self.exit)

    # -- geometry -------------------------------------------------------------------------------

    def index(self, cell: Cell) -> int:
        return cell[1] * self.width + cell[0]

    def cell(self, index: int) -> Cell:
        return index % self.width, index // self.width

    def neighbour(self, i: int, action: Action, *, through_walls: bool) -> int | None:
        """Cell reached from ``i`` by ``action``; ``None`` if it leaves the grid or hits a wall."""
        x, y = self.cell(i)
        dx, dy = action.value
        nx, ny = x + dx, y + dy
        if not (0 <= nx < self.width and 0 <= ny < self.height):
            return None
        if not through_walls and frozenset({(x, y), (nx, ny)}) in self.walls:
            return None
        return self.index((nx, ny))

    def _player_distances(self, target: int) -> np.ndarray:
        """Shortest walking distance (respecting walls) from every cell to ``target`` (BFS)."""
        dist = np.full(self.n_cells, np.inf)
        dist[target] = 0
        queue = deque([target])
        while queue:
            i = queue.popleft()
            for j in self.player_next[i]:
                if j >= 0 and dist[j] == np.inf:
                    dist[j] = dist[i] + 1
                    queue.append(j)
        return dist

    # -- dynamic programming --------------------------------------------------------------------

    def apply_terminal_values(self, values: np.ndarray) -> np.ndarray:
        """Overwrite terminal states: exit reached alive -> 1, eaten -> 0."""
        values = values.copy()
        values[self.exit, :] = 1.0
        np.fill_diagonal(values, 0.0)  # same cell = eaten (also when meeting at the exit)
        return values

    def action_values(self, next_values: np.ndarray, discount: float = 1.0) -> np.ndarray:
        """``Q[i, a, j] = discount * E[V(i', j')]``: player in ``i`` takes ``a``, minotaur in ``j``.

        Player and minotaur move simultaneously; blocked actions get ``-inf``.
        """
        # expected[i', j] = sum_k P(j -> k) * V(i', k)
        expected = next_values @ self.minotaur_transition.T
        q = discount * expected[self.player_next]  # shape (n_cells, n_actions, n_cells)
        q[self.player_next < 0] = -np.inf
        return q

    def greedy_policy(self, q: np.ndarray, atol: float = 1e-12) -> np.ndarray:
        """Greedy action per state. Ties are broken towards the exit, which gives readable plots."""
        is_best = q >= q.max(axis=1, keepdims=True) - atol
        tie_break = self.distance_to_exit[self.player_next]  # (n_cells, n_actions)
        score = np.where(is_best, tie_break[:, :, None], np.inf)
        return score.argmin(axis=1)


def solve_finite_horizon(maze: Maze, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Backward induction for question (b).

    Returns ``values[t, i, j]``, the maximal probability of exiting alive with ``t`` steps left, and
    the matching optimal ``policy[t, i, j]`` (an index into :data:`ACTIONS`) for ``t = 0..horizon``.
    """
    n = maze.n_cells
    values = np.zeros((horizon + 1, n, n))
    policy = np.zeros((horizon + 1, n, n), dtype=int)
    values[0] = maze.apply_terminal_values(np.zeros((n, n)))
    for t in range(1, horizon + 1):
        q = maze.action_values(values[t - 1])
        policy[t] = maze.greedy_policy(q)
        values[t] = maze.apply_terminal_values(q.max(axis=1))
    return values, policy


def solve_discounted(
    maze: Maze, discount: float, tol: float = 1e-12, max_iter: int = 100_000
) -> tuple[np.ndarray, np.ndarray]:
    """Value iteration for question (c): ``V(s) = max_a discount * E[V(s')]``, ``V(exit) = 1``.

    With probability ``1 - discount`` of dying before each move (life ~ Geometric with mean
    ``1 / (1 - discount)``), ``V(s)`` is exactly the probability of getting out alive.
    """
    n = maze.n_cells
    values = maze.apply_terminal_values(np.zeros((n, n)))
    for _ in range(max_iter):
        q = maze.action_values(values, discount)
        new_values = maze.apply_terminal_values(q.max(axis=1))
        converged = np.max(np.abs(new_values - values)) < tol
        values = new_values
        if converged:
            break
    return values, maze.greedy_policy(maze.action_values(values, discount))


# -- simulation ---------------------------------------------------------------------------------


@dataclass
class Game:
    outcome: str  # "exited", "eaten", "out of time" or "died"
    player_path: list[int] = field(default_factory=list)
    minotaur_path: list[int] = field(default_factory=list)

    @property
    def steps(self) -> int:
        return len(self.player_path) - 1


def play(
    maze: Maze,
    policy: np.ndarray,
    rng: np.random.Generator,
    *,
    horizon: int | None = None,
    death_prob: float = 0.0,
    max_steps: int = 100_000,
) -> Game:
    """Simulate one game.

    ``policy`` is either time-dependent ``(horizon + 1, n, n)`` (question (b), requires ``horizon``)
    or stationary ``(n, n)`` (question (c)). With ``death_prob > 0`` the player dies before each
    move with that probability.
    """
    player, minotaur = maze.start, maze.minotaur_start
    game = Game("out of time", [player], [minotaur])
    steps = horizon if horizon is not None else max_steps
    for t in range(steps):
        if death_prob and rng.random() < death_prob:
            game.outcome = "died"
            return game
        if horizon is not None:
            action = policy[horizon - t, player, minotaur]  # indexed by steps left
        else:
            action = policy[player, minotaur]
        player = maze.player_next[player, action]
        minotaur = rng.choice(maze.n_cells, p=maze.minotaur_transition[minotaur])
        game.player_path.append(int(player))
        game.minotaur_path.append(int(minotaur))
        if player == minotaur:
            game.outcome = "eaten"
            return game
        if player == maze.exit:
            game.outcome = "exited"
            return game
    return game


# -- plotting -----------------------------------------------------------------------------------


ARROW_STYLE = {"head_width": 0.15, "length_includes_head": True}


def _draw_maze(ax, maze: Maze) -> None:
    ax.set_xlim(0, maze.width)
    ax.set_ylim(maze.height, 0)
    ax.set_aspect("equal")
    ax.set_xticks(range(maze.width + 1))
    ax.set_yticks(range(maze.height + 1))
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    ax.grid(True, color="#c8d3e6")
    for a, b in (tuple(w) for w in maze.walls):
        (xa, ya), (xb, yb) = sorted((a, b))
        if ya == yb:  # wall between horizontal neighbours -> vertical line
            ax.plot([xb, xb], [ya, ya + 1], color="black", lw=4)
        else:  # wall between vertical neighbours -> horizontal line
            ax.plot([xa, xa + 1], [yb, yb], color="black", lw=4)
    for label, idx in (("A", maze.start), ("B", maze.exit)):
        x, y = maze.cell(idx)
        ax.text(x + 0.08, y + 0.22, label, fontsize=12, style="italic")


def plot_policy_and_game(
    maze: Maze, policy: np.ndarray, game: Game, steps_left: int, path: Path
) -> None:
    """Left: optimal action in every cell with the minotaur at ``B``. Right: one simulated game."""
    import matplotlib.pyplot as plt

    fig, (ax_policy, ax_game) = plt.subplots(1, 2, figsize=(11, 4.6))

    _draw_maze(ax_policy, maze)
    mx, my = maze.cell(maze.minotaur_start)
    ax_policy.add_patch(plt.Rectangle((mx, my), 1, 1, color="tab:red", alpha=0.35))
    for i in range(maze.n_cells):
        if i in (maze.minotaur_start, maze.exit):
            continue
        x, y = maze.cell(i)
        action = ACTIONS[policy[steps_left, i, maze.minotaur_start]]
        if action is Action.STAY:
            ax_policy.plot(x + 0.5, y + 0.5, "o", color="tab:blue")
        else:
            dx, dy = action.value
            start_x, start_y = x + 0.5 - 0.25 * dx, y + 0.5 - 0.25 * dy
            ax_policy.arrow(start_x, start_y, 0.4 * dx, 0.4 * dy, **ARROW_STYLE, color="tab:blue")
    ax_policy.set_title(f"Optimal action, minotaur at B, {steps_left} steps left\n(dot = stay)")

    _draw_maze(ax_game, maze)
    for cells, color, offset, name in (
        (game.player_path, "tab:blue", -0.1, "you"),
        (game.minotaur_path, "tab:red", 0.1, "minotaur"),
    ):
        xy = np.array([maze.cell(c) for c in cells], dtype=float) + 0.5 + offset
        ax_game.plot(xy[:, 0], xy[:, 1], "-o", color=color, ms=4, label=name, alpha=0.8)
    ax_game.legend(loc="upper right", fontsize=8)
    ax_game.set_title(f"Simulated game: {game.outcome} after {game.steps} steps")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_exit_probability(curves: dict[str, np.ndarray], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4))
    for label, probs in curves.items():
        ax.plot(np.arange(len(probs)), probs, "o-", ms=4, label=label)
    ax.set_xlabel("time horizon T")
    ax.set_ylabel("max P(exit alive)")
    ax.set_title("Maximal probability of exiting the maze")
    ax.grid(True, alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# -- command line -------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--horizon", type=int, default=15, help="T for the policy plot (b)")
    parser.add_argument("--max-horizon", type=int, default=30, help="largest T in the plot (b)")
    parser.add_argument("--mean-life", type=float, default=30.0, help="expected lifetime (c)")
    parser.add_argument("--games", type=int, default=10_000, help="simulated games (c)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--minotaur-respects-walls",
        action="store_true",
        help="block the minotaur by walls too (behaviour of the original 2018 notebook)",
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    passes_walls = not args.minotaur_respects_walls

    # (b) finite horizon
    curves = {}
    for can_stay in (False, True):
        maze = Maze(minotaur_can_stay=can_stay, minotaur_passes_walls=passes_walls)
        values, policy = solve_finite_horizon(maze, args.max_horizon)
        probs = values[:, maze.start, maze.minotaur_start]
        curves[f"minotaur {'can' if can_stay else 'cannot'} stand still"] = probs
        print(f"(b) minotaur can stand still = {can_stay}")
        for t in (args.horizon - 6, args.horizon - 5, args.horizon - 4, args.horizon):
            print(f"    T = {t:2d}: max P(exit) = {probs[t]:.4f}")
        if not can_stay:
            game = play(maze, policy, rng, horizon=args.horizon)
            plot_policy_and_game(maze, policy, game, args.horizon, args.out / "problem1_policy.png")
    plot_exit_probability(curves, args.out / "problem1_exit_probability.png")

    # (c) geometrically distributed life
    maze = Maze(minotaur_passes_walls=passes_walls)
    discount = 1.0 - 1.0 / args.mean_life
    values, policy = solve_discounted(maze, discount)
    games = [play(maze, policy, rng, death_prob=1.0 - discount) for _ in range(args.games)]
    exited = [g for g in games if g.outcome == "exited"]
    rate = len(exited) / len(games)
    stderr = np.sqrt(rate * (1 - rate) / len(games))
    print(f"(c) mean life {args.mean_life:g} (discount {discount:.4f})")
    print(f"    exact  P(get out alive) = {values[maze.start, maze.minotaur_start]:.4f}")
    print(f"    simulated over {len(games)} games = {rate:.4f} +/- {1.96 * stderr:.4f} (95% CI)")
    if exited:
        print(f"    mean exit time of successful games = {np.mean([g.steps for g in exited]):.2f}")
    print(f"figures saved to {args.out}/")


if __name__ == "__main__":
    main()
