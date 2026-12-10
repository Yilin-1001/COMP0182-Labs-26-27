"""88-value observation, central VDN arbitration and a numpy policy (SPEC §5.2, §5.3).

Numpy only, so the 2D runner and the ROS 2 executor (system python3) can load a trained
model; training, which needs PyTorch (~/.venvs/marl_swap), is in marl_swap/train_dqn.py.

Robots are always handled in sorted name order (A, B, C). A joint action is indexed as
a_A * 25 + a_B * 5 + a_C with each action's index in the Action declaration order
(N, S, E, W, Wait).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from marl_swap.baselines import static_joint_actions
from marl_swap.grid_builder import ArenaGrid
from marl_swap.model import Action, RobotState, Status
from marl_swap.validity import is_moving, ranks, tie_break_key

OBS_DIM = 88
N_ACTIONS = 5
N_JOINT = N_ACTIONS ** 3
D_NORM_M = 3.0
STEP_NORM = 30.0
WAIT_NORM = 10
WINDOW = 2                          # ±2 cells: a 5 x 5 window
TIE_EPS = 1e-6
ACTIONS = tuple(Action)
ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
DIRECTIONS = (Action.N, Action.S, Action.E, Action.W)
# window cells, north row first, west to east within a row
WINDOW_OFFSETS = tuple((dx, dy) for dy in range(WINDOW, -WINDOW - 1, -1) for dx in range(-WINDOW, WINDOW + 1))

# observation layout (start, end) for tests and plots
GROUPS = {"goal_wait": (0, 4), "guidance": (4, 15), "self_exec": (15, 22),
          "teammates": (22, 38), "static_window": (38, 63), "teammate_window": (63, 88)}


# ------------------------------------------------------------------ observation
def position(grid: ArenaGrid, state: RobotState) -> tuple[float, float]:
    """Where the robot is: its pose while in transit, otherwise its cell centre."""
    return state.pose_xy if state.status is Status.IN_TRANSIT else grid.center(state.cell)


def at_goal(state: RobotState) -> bool:
    return state.cell == state.goal and not is_moving(state)


def edge_progress(state: RobotState) -> float:
    return min(1.0, max(0.0, state.progress)) if state.status is Status.IN_TRANSIT else 0.0


def occupied(state: RobotState) -> set:
    """A teammate's current cell and, while it has a committed edge, that edge's target."""
    cells = {state.cell}
    if is_moving(state) and state.committed is not None:
        cells.add(state.committed.target)
    return cells


def observe_one(grid: ArenaGrid, states: dict[str, RobotState], name: str,
                rank: dict[str, float]) -> np.ndarray:
    s = states[name]
    o = np.zeros(OBS_DIM, dtype=np.float32)
    here, goal = position(grid, s), grid.center(s.goal)
    d = grid.dist(s.cell, s.goal)
    # 1. own goal and waiting
    o[0], o[1] = (goal[0] - here[0]) / D_NORM_M, (goal[1] - here[1]) / D_NORM_M
    o[2] = float(at_goal(s))
    o[3] = min(s.wait_steps, WAIT_NORM) / WAIT_NORM
    # 2. shortest-path guidance
    o[4] = min(d, STEP_NORM) / STEP_NORM
    for k, a in enumerate(ACTIONS):
        if grid.legal(s.cell, a):
            o[5 + k] = d - grid.dist(a.apply(s.cell), s.goal)
            o[10 + k] = 1.0
    # 3. own execution state
    o[15] = rank[name]
    if is_moving(s) and s.committed is not None:
        o[16] = 1.0
        o[17 + DIRECTIONS.index(s.committed.action)] = 1.0
        o[21] = edge_progress(s)
    # 4. teammates, nearest first
    others = sorted((n for n in states if n != name),
                    key=lambda n: (math.dist(position(grid, states[n]), here), n))
    for k, other in enumerate(others[:2]):
        t, base = states[other], 22 + 8 * k
        there, their_goal = position(grid, t), grid.center(t.goal)
        o[base], o[base + 1] = (there[0] - here[0]) / D_NORM_M, (there[1] - here[1]) / D_NORM_M
        o[base + 2] = (their_goal[0] - there[0]) / D_NORM_M
        o[base + 3] = (their_goal[1] - there[1]) / D_NORM_M
        o[base + 4] = float(at_goal(t))
        o[base + 5] = min(grid.dist(t.cell, t.goal), STEP_NORM) / STEP_NORM
        o[base + 6] = float(is_moving(t))
        o[base + 7] = edge_progress(t)
    # 5. local window
    taken = set().union(*(occupied(states[n]) for n in others)) if others else set()
    x, y = s.cell
    for k, (dx, dy) in enumerate(WINDOW_OFFSETS):
        c = (x + dx, y + dy)
        o[38 + k] = float(c not in grid.cells)
        o[63 + k] = float(c in taken)
    return o


def observe(grid: ArenaGrid, states: dict[str, RobotState]) -> np.ndarray:
    """(robots, 88) observations in sorted name order."""
    rank = ranks(grid, states)
    return np.stack([observe_one(grid, states, n, rank) for n in sorted(states)])


# ------------------------------------------------------------------ joint actions
def joint_index(joint: dict[str, Action]) -> int:
    index = 0
    for name in sorted(joint):
        index = index * N_ACTIONS + ACTION_INDEX[joint[name]]
    return index


def joint_indices(joints: list[dict[str, Action]]) -> np.ndarray:
    """(len(joints), robots) action indices."""
    return np.array([[ACTION_INDEX[j[n]] for n in sorted(j)] for j in joints], dtype=np.int64)


def valid_mask(joints: list[dict[str, Action]]) -> np.ndarray:
    mask = np.zeros(N_JOINT, dtype=bool)
    mask[[joint_index(j) for j in joints]] = True
    return mask


def team_values(q: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """VDN: Q_team = Σ_i Q_i(o_i, a_i) for every listed joint action (moving robots included)."""
    return q[np.arange(q.shape[0])[None, :], indices].sum(axis=1)


def greedy(q: np.ndarray, joints: list[dict[str, Action]], grid: ArenaGrid,
           states: dict[str, RobotState]) -> dict[str, Action]:
    """argmax of Q_team over the given joint actions; values within TIE_EPS of the best
    are tied and broken by validity.tie_break_key (SPEC §5.3)."""
    team = team_values(q, joint_indices(joints))
    tied = np.flatnonzero(team >= team.max() - TIE_EPS)
    if len(tied) == 1:
        return joints[int(tied[0])]
    return max((joints[int(k)] for k in tied), key=lambda j: tie_break_key(grid, states, j))


# ------------------------------------------------------------------ numpy network
class NumpyQ:
    """The shared MLP (88 → 128 → 128 → 5, ReLU) evaluated with numpy."""

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]]):
        self.layers = [(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in layers]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        h = obs
        for k, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if k < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h

    def save(self, path: Path, **meta) -> None:
        arrays = {f"w{k}": w for k, (w, _) in enumerate(self.layers)}
        arrays.update({f"b{k}": b for k, (_, b) in enumerate(self.layers)})
        arrays.update({f"meta_{k}": np.array(v) for k, v in meta.items()})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> NumpyQ:
        data = np.load(path)
        n = sum(1 for k in data.files if k.startswith("w"))
        return cls([(data[f"w{k}"], data[f"b{k}"]) for k in range(n)])


class DqnPolicy:
    """OnlinePolicy: greedy VDN arbitration over A_valid(s); with epsilon > 0 a uniform
    choice from A_valid(s) instead, with that probability (training exploration)."""

    def __init__(self, net: NumpyQ, epsilon: float = 0.0, rng=None):
        self.net, self.epsilon, self.rng = net, epsilon, rng

    @classmethod
    def load(cls, path: Path) -> DqnPolicy:
        return cls(NumpyQ.load(path))

    def q_values(self, grid: ArenaGrid, states: dict[str, RobotState]) -> np.ndarray:
        return self.net(observe(grid, states))

    def decide(self, grid, states, valid):
        if self.epsilon > 0 and self.rng is not None and self.rng.random() < self.epsilon:
            return valid[self.rng.randrange(len(valid))]
        return greedy(self.q_values(grid, states), valid, grid, states)

    def preferred_unmasked(self, grid, states):
        """What it would pick if only walls were checked (shield metric, SPEC §7.2)."""
        return greedy(self.q_values(grid, states), static_joint_actions(grid, states), grid, states)
