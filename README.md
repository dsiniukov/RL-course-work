<div align="center">

# Reinforcement Learning · KTH EL2805

**Dynamic programming, Q-learning, SARSA and Deep Q-Networks implemented from scratch for the
[EL2805 Reinforcement Learning](https://www.kth.se/student/kurser/kurs/EL2805) course at
KTH Royal Institute of Technology (autumn 2018).**

[![CI](https://github.com/dsiniukov/RL-course-work/actions/workflows/ci.yml/badge.svg)](https://github.com/dsiniukov/RL-course-work/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Keras 3](https://img.shields.io/badge/Keras_3-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-CartPole--v0-0081A5)](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![KTH EL2805](https://img.shields.io/badge/KTH-EL2805-1954A6)](https://www.kth.se/student/kurser/kurs/EL2805)
[![Last commit](https://img.shields.io/github/last-commit/dsiniukov/RL-course-work)](https://github.com/dsiniukov/RL-course-work/commits)

</div>

---

## Contents

- [Overview](#overview)
- [Quick start](#quick-start)
- [Lab 1 – The Great Escape](#lab-1--the-great-escape)
  - [Problem 1 – The Maze and the Random Minotaur](#problem-1--the-maze-and-the-random-minotaur)
  - [Problem 2 – Robbing Banks](#problem-2--robbing-banks)
  - [Problem 3 – Bank Robbing (Reloaded)](#problem-3--bank-robbing-reloaded)
- [Lab 2 – Deep Q-Learning on CartPole](#lab-2--deep-q-learning-on-cartpole)
- [Repository layout](#repository-layout)
- [Testing and CI](#testing-and-ci)
- [Notes on the 2026 refactor](#notes-on-the-2026-refactor)
- [Authors and acknowledgements](#authors-and-acknowledgements)

## Overview

Two computer labs from EL2805. Each problem is a single, self-contained Python script that solves
the task, prints the numbers asked for in the assignment and writes its figures to a `figures/`
folder next to it. The original assignment sheets are included: [Lab 1](Lab1/lab1.pdf), [Lab 2](Lab2/lab2.pdf).

| Lab | Problem | Methods | Script | Headline result |
|:---:|---|---|---|---|
| 1 | The Maze and the Random Minotaur | Finite-horizon DP, value iteration, Monte Carlo | [`problem1_minotaur_maze.py`](Lab1/problem1_minotaur_maze.py) | Escape is certain for T ≥ 11: wait one step to break parity with the minotaur |
| 1 | Robbing Banks | Discounted MDP, value iteration | [`problem2_robbing_banks.py`](Lab1/problem2_robbing_banks.py) | V\*(s₀) grows from 11 SEK (λ = 0.1) to 682 SEK (λ = 0.99) |
| 1 | Bank Robbing (Reloaded) | Q-learning, SARSA | [`problem3_bank_robbing_reloaded.py`](Lab1/problem3_bank_robbing_reloaded.py) | Q-learning learns an exactly optimal policy |
| 2 | CartPole | Deep Q-Network (experience replay + target network) | [`cartpole_dqn.py`](Lab2/cartpole/cartpole_dqn.py) | Solved (100-episode average ≥ 195) after 532 episodes, once the replay memory was enlarged |

## Quick start

```bash
git clone https://github.com/dsiniukov/RL-course-work.git
cd RL-course-work
python -m venv .venv && source .venv/bin/activate

pip install -r requirements-dev.txt               # Lab 1 (NumPy, Matplotlib) + pytest, ruff
pip install -r Lab2/cartpole/requirements.txt     # Lab 2 (Gymnasium, Keras 3, TensorFlow)

python Lab1/problem1_minotaur_maze.py             # ~3 s
python Lab1/problem2_robbing_banks.py             # ~5 s
python Lab1/problem3_bank_robbing_reloaded.py     # ~20 s (10 million Q-learning steps)
python Lab2/cartpole/cartpole_dqn.py              # a few minutes on a laptop CPU
pytest                                            # unit and regression tests
```

Every script accepts `--help`, e.g. `--horizon`, `--mean-life`, `--policy-discounts`, `--epsilons`,
`--hidden`, `--learning-rate` or `--seed`. Lab 1 only needs NumPy and Matplotlib and runs on any
Python ≥ 3.10. Lab 2 also needs TensorFlow, so use a Python version TensorFlow publishes wheels for
(it was tested with Python 3.12, TensorFlow 2.22 and Keras 3.16).

---

## Lab 1 – The Great Escape

All three problems use the same grid conventions: a cell is `(x, y)` with `y` growing downwards,
and each step you may stand still or move up, down, left or right.

### Problem 1 – The Maze and the Random Minotaur

You enter the maze at **A** while the minotaur enters at the exit **B**. The minotaur does a
uniform random walk and *passes through walls*; you cannot. If you share a cell, you are eaten.

**MDP formulation (a)**

| | |
|---|---|
| **States** | $s=(p,m)$: your cell and the minotaur's cell (30 × 30), plus the absorbing outcomes *exited* ($p=B\ne m$) and *eaten* ($p=m$) |
| **Actions** | stay, up, down, left, right, except moves into a wall or out of the maze |
| **Transitions** | both move simultaneously: you deterministically, the minotaur uniformly to one of its 2–4 neighbours (optionally it may also stand still) |
| **Objective** | reward 1 for reaching B alive within T steps, so $V_T(s_0)$ is the maximal exit probability |

**(b) Exact solution by backward induction** over the number of steps left:

$$V_t(p,m)=\max_a \sum_{m'} P(m'\mid m)\,V_{t-1}(p_a,m'),\qquad V(\text{exited})=1,\quad V(\text{eaten})=0,\quad V_0=0.$$

<p align="center"><img src="Lab1/figures/problem1_policy.png" alt="Optimal policy and a simulated game" width="95%"></p>

| Max P(exit) for horizon T | T ≤ 9 | 10 | 11 | 12 | 15 | 20 | 30 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| minotaur never stands still | 0 | 0.443 | **1** | 1 | 1 | 1 | 1 |
| minotaur may stand still | 0 | 0.638 | 0.744 | 0.788 | 0.877 | 0.953 | 0.993 |

<p align="center"><img src="Lab1/figures/problem1_exit_probability.png" alt="Exit probability vs horizon" width="60%"></p>

**Why standing still matters.** Every move flips the parity of `x + y`. A minotaur that never
stands still flips parity every step. You start on the same parity as the minotaur ((0,0) and
(4,4)), so if you also move every step a collision is always possible. Waiting **once** is safe,
because the minotaur must leave its cell and cannot land on yours. After that wait your parities
differ forever and you can never be caught. The shortest path takes 10 moves, so for T ≥ 11 escape is
certain. If the minotaur may stand still, it can re-synchronise the parity whenever it does, so
the probability only approaches 1 as T grows. With T = 10 there is no time to wait. In that case
the minotaur that sometimes stands still is the *less* dangerous one, because each pause puts the
parities out of sync until its next pause.

**(c) Geometrically distributed life (mean 30).** Dying before each move with probability 1/30
is equivalent to discounting with $\gamma = 29/30$. Value iteration on
$V(s)=\max_a \gamma\,\mathbb{E}[V(s')]$ (with $V(\text{exited})=1$, $V(\text{eaten})=0$) gives exactly
the probability of getting out alive. The policy also prefers short routes, because each extra
step costs a factor γ.

| P(get out alive) | value |
|---|---|
| exact (value iteration) | **0.691** |
| simulated, 10 000 games | 0.694 ± 0.009 (95 % CI) |
| mean exit time of successful games | 10.9 steps |

### Problem 2 – Robbing Banks

You rob Bank 1 at time 0 and the police starts at the police station (PS) of a 6 × 3 city with a
bank in every corner. Each step in a bank (without the police there) pays **10 SEK**. Getting caught
costs **50 SEK** and resets the game. The police moves randomly but always *towards* you:

* same row: up, down or towards you, with probability 1/3 each
* same column: left, right or towards you, with probability 1/3 each
* otherwise: horizontally or vertically towards you, with probability 1/2 each

Moves that would leave the city are dropped.

**MDP formulation (a).** The state is (robber cell, police cell), 18 × 18 states. There are five
actions, minus those leaving the city. Transitions follow the rules above. Being caught gives
reward −50 and goes straight back to the initial state. Rewards are discounted by λ.

**(b) Value iteration**, $V(s)=\max_a\big[r(s,a)+\lambda\sum_{s'}P(s'\mid s,a)V(s')\big]$, vectorised
over all states and actions and run until $\lVert V_{k+1}-V_k\rVert_\infty<10^{-8}$:

| λ | 0.1 | 0.5 | 0.7 | 0.9 | 0.99 |
|---|:---:|:---:|:---:|:---:|:---:|
| $V^*(s_0)$ [SEK] | 11.0 | 17.6 | 26.7 | 71.8 | 682.5 |
| sweeps to converge | 11 | 31 | 60 | 198 | 2063 |

<p align="center">
  <img src="Lab1/figures/problem2_value.png" alt="Value of the initial state vs discount" width="48%">
  <img src="Lab1/figures/problem2_convergence.png" alt="Value iteration convergence" width="48%">
</p>
<p align="center"><img src="Lab1/figures/problem2_policy.png" alt="Optimal policies for different discount factors" width="100%"></p>

**Behaviour.**

* **The optimal robber is never caught.** In 10 000-step simulations there were no arrests for any
  λ, because a certain −50 now outweighs any bank reward.
* **λ changes *where* the robber works.** A myopic robber (λ ≲ 0.65) stays near the police to keep
  hitting the closest banks. A far-sighted robber (λ ≳ 0.77) moves away to the banks on the far
  side (red arrows above). The long-run income is about 6.8 SEK per step for every λ, so
  $V^*(s_0)\approx 6.8/(1-\lambda)$ as λ → 1.
* **The robber walks "through" the police.** Moves are simultaneous and only a shared cell counts as
  a capture. The robber can therefore step into the police's current cell, which the police is
  forced to leave, and the optimal policy uses this trick.

### Problem 3 – Bank Robbing (Reloaded)

A 4 × 4 town. You start at A = (0,0), the bank is at B = (1,1) and the police starts in the
opposite corner and walks uniformly at random. Each step in the bank pays 1 SEK and each capture
costs 10 SEK, with discount λ = 0.8. This time the robber does **not** know the model and must learn
from experience. The step size is $1/n(s,a)^{2/3}$.

We do know the model, so the script also computes the exact $Q^*$ and evaluates learned policies
exactly. That makes convergence something you can check, not just eyeball.

| Algorithm | Steps | $\max_a Q(s_0,a)$ | Exact $V^*(s_0)$ |
|---|---|:---:|:---:|
| (a) Q-learning, uniform exploration | 10⁷ | 3.440 | 3.426 |
| (b) SARSA, ε = 0.05 / 0.1 / 0.2 / 0.3 / 0.5 | 2·10⁶ each | 3.07 / 2.99 / 2.48 / 2.10 / 1.17 | 3.426 |

<p align="center">
  <img src="Lab1/figures/problem3_qlearning.png" alt="Q-learning convergence" width="48%">
  <img src="Lab1/figures/problem3_sarsa.png" alt="SARSA convergence for several epsilons" width="48%">
</p>

* **Q-learning** is off-policy, so it converges to $Q^*$ even though it explores completely at random.
  The greedy policy it learns is exactly optimal: evaluated on the true model it is worth 3.4263,
  which equals $V^*(s_0)$.
* **SARSA** is on-policy, so it learns the value of the ε-greedy policy it follows. That value drops
  as ε grows, because random moves near the police cost money.
* The initial state (robber at A, police in the far corner) is rarely revisited once the robber
  has learned to stay near the bank. Its estimate therefore moves in steps.

---

## Lab 2 – Deep Q-Learning on CartPole

**Problem formulation (a).** The state $s=(x,\dot x,\theta,\dot\theta)\in\mathbb{R}^4$ is continuous:
cart position and velocity, pole angle and angular velocity. There are two actions, pushing the
cart left or right. The reward is +1 for every step the pole stays within ±12° and the cart within
±2.4 m. An episode ends on failure or after 200 steps (`CartPole-v0`). The task counts as solved
when the average score over 100 consecutive episodes reaches **195**. Because the state space is
continuous, a lookup table would need a coarse discretisation. Instead, a neural network
approximates $Q(s,\cdot)$ and generalises between nearby states.

**Algorithm 1 of the lab sheet ↔ code (b).**

| Algorithm 1 | Code |
|---|---|
| line 3: ε-greedy action | `DQNAgent.get_action` |
| lines 4–5: store experience, dropping the oldest | `DQNAgent.append_sample` (a `deque` with `maxlen`) |
| lines 6–7: sample a mini-batch uniformly | `DQNAgent.train_model` |
| lines 8–10: targets $y_i=r_i+\lambda\max_a Q_{\phi'}(s'_i,a)$ | `DQNAgent.compute_targets` |
| line 11: gradient step on $(Q_\phi(s_i,a_i)-y_i)^2$ | `model.train_on_batch` in `train_model` |
| line 14: copy weights to the target network | `DQNAgent.update_target_model`, every `--target-update` episodes |
| lines 15–16: stop when solved | `train(..., check_solve=True)` |

**Model (c).** An MLP maps the 4 state variables to one Q-value per action:
`Input(4) → Dense(32, ReLU) → Dense(16, ReLU) → Dense(2, linear)`, with He-uniform initialisation,
MSE loss and Adam.

**Hyperparameters (f–i).** The assignment fixed ε, the batch size and `train_start`. Everything
else can be set from the command line:

| Parameter | 2018 submission | Now | Flag |
|---|---|---|---|
| hidden layers | 32 × 16 (2nd layer accidentally linear) | 32 × 16, ReLU | `--hidden` |
| discount λ | 0.98 | 0.98 | `--discount` |
| learning rate (Adam) | 0.005 | **0.001** | `--learning-rate` |
| replay memory | 1 000 | **10 000** | `--memory-size` |
| target-network update | every 5 episodes | every 5 episodes | `--target-update` |
| ε / batch size / train start | 0.02 / 32 / 1 000 (fixed) | same | – |

**Results (i).** With the 2018 hyperparameters the agent learns to balance, reaching a 100-episode
average of up to 178, but it keeps collapsing and never solves the task in 1 000 episodes. A replay
memory of 1 000 transitions holds only about five good episodes. Once the agent is good, the memory
fills with easy states, the agent forgets what failure looks like and its Q-values drift. A small
search over the free hyperparameters (seed 0, 32 × 16 network unless noted) shows that the memory
size is the decisive change:

| Change from the 2018 settings | Solved at episode* |
|---|:---:|
| none | not solved (best average 178) |
| memory 10 000 | 744 |
| **memory 10 000, learning rate 0.001 (new default)** | **532** (seeds 1 and 2: 792, 576) |
| memory 20 000, learning rate 0.0005, λ = 0.99 | 504 |
| memory 5 000, learning rate 0.001, λ = 0.99, target update every episode | 511 |
| memory 10 000, learning rate 0.001, λ = 0.95 | 675 |
| 32 × 32 network, memory 10 000, learning rate 0.001, target update every 2 episodes | 715 |
| 64 × 64 network, memory 10 000, learning rate 0.001, λ = 0.99 | not solved (best 193) |

<sub>* last episode of the first 100-episode window with an average score ≥ 195.</sub>

<p align="center">
  <img src="Lab2/cartpole/figures/dqn_scores.png" alt="DQN training scores" width="49%">
  <img src="Lab2/cartpole/figures/dqn_q_values.png" alt="Mean max Q-value per episode" width="49%">
</p>

The right-hand plot tracks the mean of $\max_a Q(s,a)$ over 10 000 states collected with a random
policy. It rises towards $1/(1-\lambda)=50$, the discounted return of balancing forever.

**Network size (f).** The comparison below uses the new hyperparameters with early stopping
switched off (800 episodes, seed 0):

| Hidden layers | 32 | 32 × 32 | 32 × 32 × 32 |
|---|:---:|:---:|:---:|
| best 100-episode average | 196.8 (solved at 526) | 193.1 | 188.8 |
| 100-episode average at episode 800 | 167.5 | 139.2 | 176.7 |

<p align="center"><img src="Lab2/cartpole/figures/network_search_scores.png" alt="Scores for 1, 2 and 3 hidden layers" width="70%"></p>

Deeper networks fit faster at first: 32 × 32 averages about 190 by episode 260, compared with about
130 for a single layer. They are not more stable, though. Every network keeps oscillating as long
as training continues, the classic instability of DQN with a small replay memory and a fixed ε. For
a 4-dimensional state, one hidden layer of 32 units is already enough capacity. The real levers
are the replay memory, the learning rate and stopping once solved. This is a single-seed comparison
and should be read as indicative only.

Reproduce these runs with:

```bash
python Lab2/cartpole/cartpole_dqn.py                                   # default model, stops once solved
python Lab2/cartpole/cartpole_dqn.py --memory-size 1000 --learning-rate 0.005   # 2018 settings
python Lab2/cartpole/cartpole_dqn.py --hidden 32 --hidden 32 32 --hidden 32 32 32 \
    --no-check-solve --episodes 800 --prefix network_search            # network-size comparison
```

---

## Repository layout

```
.
├── Lab1/
│   ├── lab1.pdf                            # assignment: The Great Escape
│   ├── problem1_minotaur_maze.py           # P1: finite-horizon DP + geometric-life value iteration
│   ├── problem2_robbing_banks.py           # P2: discounted MDP, value iteration
│   ├── problem3_bank_robbing_reloaded.py   # P3: Q-learning and SARSA
│   └── figures/
├── Lab2/
│   ├── lab2.pdf                            # assignment: Deep Q-Learning
│   └── cartpole/
│       ├── cartpole_dqn.py                 # DQN agent, training loop, plots, CLI
│       ├── requirements.txt
│       └── figures/
├── tests/                                  # pytest suite (Lab 2 tests skip without TensorFlow)
├── .github/workflows/ci.yml                # lint + tests on every push
├── pyproject.toml                          # ruff and pytest configuration
├── requirements.txt                        # Lab 1 dependencies
└── requirements-dev.txt                    # + pytest, ruff
```

## Testing and CI

```bash
pytest          # all tests; the Lab 2 tests are skipped if TensorFlow/Gymnasium are missing
ruff check .    # lint
```

The tests check the models against the assignment text. Examples: the police moves in every case,
the minotaur's transition matrix and the shortest path through the maze. They also check the
results: Bellman residuals, Q-learning convergence to the exact $Q^*$, simulation against the exact
value, and the DQN targets for terminal and non-terminal transitions. One regression test
reproduces the exit probabilities printed by the original 2018 notebook. GitHub Actions runs
`ruff`, runs the Lab 1 tests on Python 3.10, 3.12 and 3.13, executes every Lab 1 script and runs a
Lab 2 smoke test.

## Notes on the 2026 refactor

The labs were handed in in 2018. In 2026 the code was revisited. It no longer ran on current
libraries, and a review against the assignment text turned up several bugs:

| Where | Problem in the 2018 code | Fix |
|---|---|---|
| P1 | The minotaur was blocked by walls; the assignment says it walks through them. | Follows the assignment; the old rule is still available via `--minotaur-respects-walls` and reproduces the 2018 numbers exactly (e.g. P(exit, T = 10) = 0.1346). |
| P1 | Three overlapping implementations: a prototype script, a notebook and a Tk GUI. One method raised `NameError`. | One module with a vectorised DP. Matplotlib figures replace the GUI. |
| P2 | The expected next value read only the first **2** of the police's **3** possible moves but divided by 3. | Explicit police rules and a dense transition tensor; a regression test covers it. |
| P2 | Indexed with a list of tuples, which NumPy ≥ 1.23 interprets differently. Value iteration **diverged to ∞**. | Vectorised value iteration that runs to a tolerance instead of a 100-sweep cap. |
| P2 | Being caught ended the game instead of resetting it. | A capture now returns to the initial state, as the assignment specifies. |
| P3 | Q-learning bootstrapped on a max over all 5 actions, including illegal ones whose Q stayed 0. | Illegal actions are masked. This was harmless here only because $V^*\ge 0$ everywhere. |
| Lab 2 | Every hidden layer after the first used a **linear** activation, so the 2- and 3-layer networks in the sweep were no more expressive than one ReLU layer. | ReLU in every hidden layer. |
| Lab 2 | Training code duplicated in an unused `runner()` that relied on globals. `sys.exit()` on success skipped saving the plots. | One `train()` function and a CLI for topology and hyperparameter sweeps. |
| Lab 2 | `gym` and Keras 2 APIs (`Adam(lr=...)`) no longer exist. Hitting the 200-step time limit was treated as a terminal state. | Gymnasium and Keras 3. Bootstrapping now uses `terminated` and ignores `truncated`. |

The scripts also gained docstrings, type hints, command-line options and seeds for reproducible
runs.

## Authors and acknowledgements

Lab group: **Dmytro Siniukov** and lab partner **yonk** (git author name).

The assignments and the skeleton of `cartpole_dqn.py` were provided by the EL2805 course staff at
KTH, Department of Automatic Control.

> **Academic integrity.** This repository is shared as a record of our own coursework. If you are
> taking EL2805, follow KTH's rules on cheating and plagiarism and do not hand in this code or
> these results as your own.
