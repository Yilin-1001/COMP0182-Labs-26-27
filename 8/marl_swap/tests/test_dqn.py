"""Step 7: observation, VDN arbitration, Double DQN target, replay and training (SPEC §5).

The torch parts are skipped under a python without PyTorch (use ~/.venvs/marl_swap)."""

import random

import numpy as np
import pytest

from marl_swap.baselines import RulePolicy
from marl_swap.dqn_vdn import (GROUPS, N_JOINT, OBS_DIM, WINDOW_OFFSETS, DqnPolicy, NumpyQ, greedy,
                               joint_index, joint_indices, observe, team_values, valid_mask)
from marl_swap.env_2d import Env2D, scenario_from_cells
from marl_swap.grid_builder import ArenaGrid, GridMeta, _all_pairs
from marl_swap.model import Action, DelayEvent, Move, Status
from marl_swap.runner import run_online
from marl_swap.tests.support import open_grid, states_at
from marl_swap.validity import tie_break_key, valid_joint_actions

GRID = open_grid(12, 12)


def _grid(cells):
    cells = frozenset(cells)
    edges = frozenset(e for c in cells for e in ((c, (c[0] + 1, c[1])), (c, (c[0], c[1] + 1))) if e[1] in cells)
    meta = GridMeta("test", "", 0.0, 0.0, 0.0, (12, 12))
    return ArenaGrid(meta, cells, edges, {e: 1.0 for e in edges}, {}, {}, _all_pairs(cells, edges))


# A corridor y = 0, x = 0..6 with a pocket (3, 1..3) above its middle; C stands alone far away.
CORRIDOR = _grid({(x, 0) for x in range(7)} | {(3, y) for y in range(1, 4)} | {(0, 7)})
SWAP = scenario_from_cells("swap", {"A": (0, 0), "B": (6, 0), "C": (0, 7)},
                           {"A": (6, 0), "B": (0, 0), "C": (0, 7)})


# ------------------------------------------------------------------ observation
def test_observation_has_88_values_in_documented_groups():
    states = states_at(GRID, {"A": (2, 2), "B": (6, 2), "C": (2, 9)}, {"A": (8, 4), "B": (6, 2), "C": (0, 9)})
    obs = observe(GRID, states)
    assert obs.shape == (3, OBS_DIM) and obs.dtype == np.float32
    assert sum(b - a for a, b in GROUPS.values()) == OBS_DIM and len(WINDOW_OFFSETS) == 25
    a = obs[0]
    assert a[0] == pytest.approx(6 * 0.15 / 3.0) and a[1] == pytest.approx(2 * 0.15 / 3.0)
    assert a[2] == 0.0 and obs[1][2] == 1.0                  # B is at its goal
    assert a[4] == pytest.approx(8 / 30.0)
    assert list(a[5:10]) == [1, -1, 1, -1, 0]                # Δd for N, S, E, W, Wait
    assert list(a[10:15]) == [1, 1, 1, 1, 1]
    assert a[15] == 1.0 and obs[1][15] == 0.0                # rank: most steps left first


def test_idle_robot_has_zero_direction_and_progress_moving_robot_has_them():
    states = states_at(GRID, {"A": (2, 2), "B": (6, 2), "C": (2, 9)})
    obs = observe(GRID, states)
    assert not obs[0][16:22].any()
    s = states["A"]
    s.status, s.committed, s.progress = Status.IN_TRANSIT, Move((2, 2), (3, 2)), 0.4
    s.pose_xy = (GRID.center((2, 2))[0] + 0.06, GRID.center((2, 2))[1])
    a = observe(GRID, states)[0]
    assert a[16] == 1.0 and list(a[17:21]) == [0, 0, 1, 0] and a[21] == pytest.approx(0.4)
    assert a[0] == pytest.approx(-0.06 / 3.0)               # offsets use the pose, not the cell


def test_teammates_are_sorted_by_distance_and_window_marks_walls_and_robots():
    states = states_at(GRID, {"A": (0, 0), "B": (9, 9), "C": (1, 2)})
    a = observe(GRID, states)[0]
    assert a[22] == pytest.approx(0.15 / 3.0) and a[23] == pytest.approx(0.30 / 3.0)   # C first
    assert a[30] == pytest.approx(1.35 / 3.0)                                          # then B
    static = dict(zip(WINDOW_OFFSETS, a[38:63]))
    robots = dict(zip(WINDOW_OFFSETS, a[63:88]))
    assert static[(-1, 0)] == 1.0 and static[(0, -2)] == 1.0 and static[(1, 1)] == 0.0
    assert robots[(1, 2)] == 1.0 and sum(robots.values()) == 1.0
    c = states["C"]
    c.status, c.committed = Status.IN_TRANSIT, Move((1, 2), (1, 1))
    robots = dict(zip(WINDOW_OFFSETS, observe(GRID, states)[0][63:88]))
    assert robots[(1, 2)] == 1.0 and robots[(1, 1)] == 1.0   # cell and committed target


def test_observation_does_not_depend_on_map_size():
    cells = {"A": (2, 2), "B": (6, 2), "C": (2, 9)}
    small, large = open_grid(12, 12), open_grid(30, 30)
    assert np.array_equal(observe(small, states_at(small, cells)), observe(large, states_at(large, cells)))


def test_wait_counter_counts_idle_ticks_and_resets_on_a_move():
    env = Env2D(GRID, scenario_from_cells("w", {"A": (2, 2), "B": (6, 2), "C": (2, 9)},
                                          {"A": (3, 2), "B": (6, 2), "C": (2, 9)}))
    wait = {"A": Action.WAIT, "B": Action.WAIT, "C": Action.WAIT}
    env.step(wait)
    env.step(wait)
    assert env.states["A"].wait_steps == 2 and observe(GRID, env.states)[0][3] == pytest.approx(0.2)
    env.step({**wait, "A": Action.E})
    assert env.states["A"].wait_steps == 0


# ------------------------------------------------------------------ arbitration
def test_joint_index_matches_team_values():
    q = np.arange(15, dtype=np.float32).reshape(3, 5)
    joint = {"A": Action.E, "B": Action.WAIT, "C": Action.N}
    assert joint_index(joint) == 2 * 25 + 4 * 5 + 0
    assert team_values(q, joint_indices([joint]))[0] == q[0, 2] + q[1, 4] + q[2, 0]


def test_greedy_breaks_ties_with_the_shared_rule():
    states = states_at(GRID, {"A": (2, 2), "B": (6, 2), "C": (2, 9)}, {"A": (8, 2), "B": (6, 6), "C": (2, 9)})
    valid = valid_joint_actions(GRID, states)
    chosen = greedy(np.zeros((3, 5), np.float32), valid, GRID, states)
    assert chosen == max(valid, key=lambda j: tie_break_key(GRID, states, j))
    q = np.zeros((3, 5), np.float32)
    q[0, 4] = 1.0                                            # A prefers to wait
    assert greedy(q, valid, GRID, states)["A"] is Action.WAIT


def test_moving_robots_keep_their_forced_action_in_the_sum():
    states = states_at(GRID, {"A": (2, 2), "B": (6, 2), "C": (2, 9)})
    b = states["B"]
    b.status, b.committed, b.pose_xy = Status.IN_TRANSIT, Move((6, 2), (6, 3)), GRID.center((6, 2))
    valid = valid_joint_actions(GRID, states)
    assert {j["B"] for j in valid} == {Action.N}
    q = np.zeros((3, 5), np.float32)
    q[1, 4] = 100.0                                          # B's Wait is not available
    assert greedy(q, valid, GRID, states)["B"] is Action.N
    mask = valid_mask(valid)
    assert mask.shape == (N_JOINT,) and mask.sum() == len(valid)


def test_numpy_policy_round_trips_through_a_file(tmp_path):
    rng = np.random.default_rng(0)
    net = NumpyQ([(rng.normal(size=(88, 128)), rng.normal(size=128)), (rng.normal(size=(128, 128)), rng.normal(size=128)),
                  (rng.normal(size=(128, 5)), rng.normal(size=5))])
    net.save(tmp_path / "m.npz", tick=3)
    obs = rng.normal(size=(3, 88)).astype(np.float32)
    assert np.allclose(NumpyQ.load(tmp_path / "m.npz")(obs), net(obs))


# ------------------------------------------------------------------ training (torch)
def _torch():
    return pytest.importorskip("torch")


def test_numpy_network_matches_torch():
    torch = _torch()
    from marl_swap.train_dqn import QNet
    torch.manual_seed(0)
    net = QNet()
    obs = np.random.default_rng(1).normal(size=(3, 88)).astype(np.float32)
    assert np.allclose(net(torch.as_tensor(obs)).detach().numpy(), net.to_numpy()(obs), atol=1e-5)


def test_team_table_uses_the_joint_index_order():
    torch = _torch()
    from marl_swap.train_dqn import team_table
    q = np.random.default_rng(2).normal(size=(3, 5)).astype(np.float32)
    table = team_table(torch.as_tensor(q)[None])[0].numpy()
    joints = [{"A": a, "B": b, "C": c} for a in Action for b in Action for c in Action]
    assert np.allclose(table[[joint_index(j) for j in joints]], team_values(q, joint_indices(joints)))


def test_double_dqn_target_respects_mask_and_terminal():
    torch = _torch()
    from marl_swap.train_dqn import QNet, td_loss, team_table

    class Fixed(QNet):
        def __init__(self, q):
            super().__init__()
            self.q = torch.as_tensor(q)

        def forward(self, obs):
            return self.q.repeat(obs.shape[0] // 3, 1)

    online_q = np.zeros((3, 5), np.float32)
    online_q[0, 0] = 5.0                                     # best joint: A=N, but masked out
    target_q = np.full((3, 5), 1.0, np.float32)
    target_q[0, 0] = 50.0
    mask = np.zeros(N_JOINT, bool)
    mask[joint_index({"A": Action.WAIT, "B": Action.WAIT, "C": Action.WAIT})] = True
    batch = {"obs": torch.zeros(2, 3, 88), "act": torch.full((2, 3), 4), "rew": torch.tensor([1.0, 1.0]),
             "next_obs": torch.zeros(2, 3, 88), "next_mask": torch.as_tensor(np.stack([mask, mask])),
             "terminal": torch.tensor([0.0, 1.0])}
    online, target = Fixed(online_q), Fixed(target_q)
    taken = 0.0                                              # online Q of (Wait, Wait, Wait)
    y = np.array([1.0 + 0.9 * 3.0, 1.0])                     # only the valid joint is bootstrapped
    expected = torch.nn.functional.smooth_l1_loss(torch.full((2,), taken), torch.as_tensor(y, dtype=torch.float32))
    assert float(td_loss(online, target, batch, 0.9)) == pytest.approx(float(expected))
    assert team_table(torch.as_tensor(target_q)[None]).shape == (1, N_JOINT)


class _Fixed:
    def __init__(self, scenario):
        self.scenario = scenario

    def sample(self):
        return self.scenario


def test_replay_separates_terminal_from_truncated():
    torch = _torch()
    from marl_swap.train_dqn import Config, Trainer
    short = scenario_from_cells("s", {"A": (2, 2), "B": (6, 2), "C": (2, 9)}, {"A": (3, 2), "B": (6, 2), "C": (2, 9)})
    trainer = Trainer(Config(device="cpu", warmup=10 ** 9, eps_start=0.0, eps_end=0.0), GRID, _Fixed(short))
    with torch.no_grad():
        for p in trainer.online.parameters():
            p.zero_()                                        # Q = 0: the tie-break moves A east
    trainer.step()
    r = trainer.replay
    assert r.size == 1 and r.terminal[0] == 1.0 and not r.truncated[0]
    assert list(r.act[0]) == [2, 4, 4]
    trainer.sampler = _Fixed(scenario_from_cells("t", {"A": (2, 2), "B": (6, 2), "C": (2, 9)},
                                                 {"A": (9, 2), "B": (6, 2), "C": (2, 9)}))
    trainer._new_episode()
    trainer.env.max_ticks = 1
    trainer.step()
    assert r.terminal[1] == 0.0 and r.truncated[1] and r.next_mask[1].any()


def test_training_is_reproducible_for_a_fixed_seed():
    torch = _torch()
    from marl_swap.train_dqn import Config, Trainer
    scenario = scenario_from_cells("r", {"A": (1, 1), "B": (8, 1), "C": (4, 8)}, {"A": (8, 1), "B": (1, 1), "C": (4, 3)},
                                   [DelayEvent("A", 2, 3)])
    runs = []
    for _ in range(2):
        trainer = Trainer(Config(device="cpu", warmup=100, batch=32, seed=5), GRID, _Fixed(scenario))
        for _ in range(300):
            trainer.step()
        runs.append((trainer.losses, [p.detach().clone() for p in trainer.online.parameters()]))
    assert runs[0][0] == runs[1][0] and len(runs[0][0]) > 0
    assert all(torch.equal(a, b) for a, b in zip(runs[0][1], runs[1][1]))


def test_rule_policy_deadlocks_in_the_corridor_but_dqn_learns_to_yield():
    _torch()
    from marl_swap.train_dqn import Config, Trainer
    assert not run_online(CORRIDOR, SWAP, RulePolicy(), "rule", False).metrics["success"]
    cfg = Config(ticks=12_000, device="cpu", warmup=500, batch=64, eps_fraction=0.5, seed=0)
    trainer = Trainer(cfg, CORRIDOR, _Fixed(SWAP))
    while trainer.tick < cfg.ticks:
        trainer.step()
    metrics = run_online(CORRIDOR, SWAP, DqnPolicy(trainer.online.to_numpy()), "dqn", False).metrics
    assert metrics["success"] and metrics["violations"] == 0
