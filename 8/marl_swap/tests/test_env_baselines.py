"""Step 3: the 2D environment, the CBS wrapper with ADG execution and the rule policy."""

import json
import random
from functools import lru_cache

import pytest

from exercises.cbs import cbs_plan
from exercises.space_time_astar import space_time_a_star
from marl_swap.adg import plan_moves
from marl_swap.baselines import CbsPlanner, Exhausted, RulePolicy, blocked_edges, edge_blocking_low_level
from marl_swap.env_2d import Env2D, scenario_from_cells
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid
from marl_swap.model import Action, DelayEvent, Move, Status
from marl_swap import runner
from marl_swap.eventlog import EventLog
from marl_swap.runner import run_cbs_adg, run_online
from marl_swap.tests.support import open_grid

GRID = open_grid(12, 12)


@lru_cache(maxsize=None)
def real_grid():
    return ArenaGrid.load(DEFAULT_OUT)


def _scenario(starts, goals, delays=None):
    return scenario_from_cells("t", starts, goals, delays)


# ----------------------------------------------------------------- environment
def test_ordered_pair_completes_in_one_tick_without_delays():
    env = Env2D(GRID, _scenario({"A": (3, 5), "B": (0, 5), "C": (9, 9)},
                                {"A": (4, 5), "B": (1, 5), "C": (9, 9)}))
    env.submit({"A": Move((3, 5), (4, 5)), "B": Move((0, 5), (1, 5))})
    assert env.states["B"].status is Status.DEFERRED
    info = env.tick()
    assert info.arrived == ["A", "B"] and env.t == 1
    assert env.done and env.failure is None
    assert [e["type"] for e in env.log.events].count("release") == 1
    assert env.metrics()["makespan_exec"] == 1 and env.min_sep_m >= 0.34 - 1e-9


def test_delay_stalls_mid_edge_for_delta_k_extra_ticks():
    delay = DelayEvent("A", trigger_step=0, delta_k=3, progress=0.5)
    env = Env2D(GRID, _scenario({"A": (3, 5), "B": (9, 9), "C": (0, 0)},
                                {"A": (4, 5), "B": (9, 9), "C": (0, 0)}, [delay]))
    env.submit({"A": Move((3, 5), (4, 5))})
    arrivals = [env.tick().arrived for _ in range(4)]
    assert arrivals == [[], [], [], ["A"]]                       # 1 + Δk ticks
    assert env.done and env.metrics()["makespan_exec"] == 4
    on, off = env.log.of_type("delay_on")[0], env.log.of_type("delay_off")[0]
    assert on["t"] == 0 and on["data"]["progress"] == 0.5 and off["data"]["ticks"] == 4


def test_a_slows_b_is_blocked_c_moves_on():
    """SPEC §3.3 / §8.2: fixed requests. A stalls 20 % along (3,5)->(4,5); B's request
    (0,5)->(1,5) would end 0.33 m from A's remaining sweep, so the executor blocks it until
    A has arrived (0.45 m); C finishes an independent edge inside the delay window."""
    delay = DelayEvent("A", trigger_step=0, delta_k=3, progress=0.2)
    env = Env2D(GRID, _scenario({"A": (3, 5), "B": (0, 5), "C": (8, 8)},
                                {"A": (4, 5), "B": (1, 5), "C": (8, 9)}, [delay]))
    assert env.submit({"A": Move((3, 5), (4, 5))}).accepted
    env.tick()
    blocked = env.submit({"B": Move((0, 5), (1, 5))})
    assert not blocked.accepted and "in_transit" in blocked.reason
    assert env.log.of_type("block")[0]["data"]["reason"] == blocked.reason
    assert env.submit({"C": Move((8, 8), (8, 9))}).accepted
    assert env.tick().arrived == ["C"]                            # inside the delay window
    assert env.states["A"].status is Status.IN_TRANSIT and env.states["A"].progress == pytest.approx(0.2)
    while env.states["A"].status is Status.IN_TRANSIT:
        assert not env.submit({"B": Move((0, 5), (1, 5))}).accepted
        env.tick()
    assert env.submit({"B": Move((0, 5), (1, 5))}).accepted
    env.tick()
    assert env.done and env.failure is None and env.violations == 0


def test_rewards_step_cost_success_and_shaping():
    env = Env2D(GRID, _scenario({"A": (0, 0), "B": (5, 5), "C": (9, 9)},
                                {"A": (2, 0), "B": (5, 5), "C": (9, 9)}), shaping=False)
    _, reward, terminal, truncated = env.step({"A": Action.E, "B": Action.WAIT, "C": Action.WAIT})
    assert reward == pytest.approx(-0.1) and not terminal and not truncated
    _, reward, terminal, _ = env.step({"A": Action.E, "B": Action.WAIT, "C": Action.WAIT})
    assert reward == pytest.approx(20.0) and terminal
    shaped = Env2D(GRID, _scenario({"A": (0, 0), "B": (5, 5), "C": (9, 9)},
                                   {"A": (2, 0), "B": (5, 5), "C": (9, 9)}))
    _, reward, _, _ = shaped.step({"A": Action.E, "B": Action.WAIT, "C": Action.WAIT})
    assert reward == pytest.approx(-0.1 + 0.99 * -0.1 - -0.2)    # Φ: -0.2 -> -0.1


def test_timeout_is_a_truncation():
    env = Env2D(GRID, _scenario({"A": (0, 0), "B": (5, 5), "C": (9, 9)},
                                {"A": (11, 11), "B": (5, 5), "C": (9, 9)}), max_ticks=3,
                no_progress_ticks=99)
    for _ in range(3):
        _, _, terminal, truncated = env.step({"A": Action.WAIT, "B": Action.WAIT, "C": Action.WAIT})
    assert truncated and not terminal and env.failure == "timeout"


# ----------------------------------------------------------------- CBS wrapper
SMALL_CASES = [   # 3-cycles CBS solves within a few hundred expansions
    ({"A": (6, 18), "B": (6, 4), "C": (18, 18)}, {"A": (6, 4), "B": (6, 18), "C": (18, 4)}),
    ({"A": (15, 10), "B": (8, 14), "C": (17, 13)}, {"A": (8, 14), "B": (17, 13), "C": (15, 10)}),
    ({"A": (7, 13), "B": (17, 5), "C": (6, 4)}, {"A": (17, 5), "B": (6, 4), "C": (7, 13)}),
]


@pytest.mark.parametrize("starts, goals", SMALL_CASES)
def test_cbs_wrapper_matches_lab8_cbs_exactly(starts, goals):
    grid = real_grid()
    assert not blocked_edges(grid)                               # every neighbour pair is an edge
    assert edge_blocking_low_level(grid) is space_time_a_star
    ours = CbsPlanner().plan(grid, starts, goals)
    lab8 = cbs_plan(nav2_cost_map=grid.to_lab8_costmap(), starts=starts, goals=goals,
                    low_level=space_time_a_star, max_expansions=10000, min_separation_m=0.34)
    assert ours == {n: [tuple(c) for c in p] for n, p in lab8.items()}


def test_low_level_respects_blocked_edges():
    grid = open_grid(5, 3)
    blocked_grid = ArenaGrid(grid.meta, grid.cells, grid.edges - {((2, 0), (2, 1)), ((2, 1), (2, 2))},
                             grid.edge_clearance_m, {}, {}, grid.distances)
    assert blocked_edges(blocked_grid) == {((2, 0), (2, 1)), ((2, 1), (2, 0)),
                                           ((2, 1), (2, 2)), ((2, 2), (2, 1))}
    low = edge_blocking_low_level(blocked_grid)
    path = low(nav2_cost_map=blocked_grid.to_lab8_costmap(), start_point=(2, 1), goal_point=(2, 2))
    assert path[0] == (2, 1) and path[-1] == (2, 2) and len(path) - 1 == 3   # around, not across
    direct = space_time_a_star(nav2_cost_map=grid.to_lab8_costmap(), start_point=(2, 1), goal_point=(2, 2))
    assert direct == [(2, 1), (2, 2)]


def test_cbs_budget_exhaustion_is_reported():
    planner = CbsPlanner(max_expansions=1)
    result = planner.plan(real_grid(), *SMALL_CASES[0])
    assert result == Exhausted(1) and planner.last_planning_ms > 0


@pytest.mark.parametrize("starts, goals", SMALL_CASES)
def test_cbs_adg_without_delays_executes_in_the_nominal_steps(starts, goals):
    grid = real_grid()
    log = run_cbs_adg(grid, _scenario(starts, goals), use_delays=False)
    m = log.metrics
    assert m["success"] and m["nominal_valid"] and m["adg_mismatch"] == 0
    assert (m["makespan_exec"], m["soc_exec"]) == (m["makespan_nominal"], m["soc_nominal"])
    assert m["min_sep_m"] >= 0.34 - 1e-9 and m["violations"] == 0


@pytest.mark.parametrize("seed", range(6))
def test_cbs_adg_with_delays_waits_and_stays_safe(seed):
    grid = real_grid()
    rng = random.Random(100 + seed)
    starts, goals = SMALL_CASES[seed % len(SMALL_CASES)]
    paths = CbsPlanner().plan(grid, starts, goals)
    trigger = rng.randint(3, 8)
    # a robot that still starts a move at or after the trigger step, so the delay fires
    late = sorted(n for n, moves in plan_moves(paths).items() if moves and moves[-1].step - 1 >= trigger)
    delays = [DelayEvent(rng.choice(late), trigger, rng.choice([3, 5, 8]))]
    log = run_cbs_adg(grid, _scenario(starts, goals, delays), paths=paths)
    m = log.metrics
    assert m["delays_fired"] == 1
    assert m["success"] and m["adg_mismatch"] == 0 and m["violations"] == 0
    assert m["makespan_exec"] >= m["makespan_nominal"]


# ----------------------------------------------------------------- rule policy
def test_rule_policy_reaches_goals_when_paths_are_independent():
    log = run_online(GRID, _scenario({"A": (0, 0), "B": (0, 11), "C": (11, 0)},
                                     {"A": (5, 0), "B": (5, 11), "C": (11, 5)}), RulePolicy(), "rule")
    assert log.metrics["success"] and log.metrics["soc_exec"] == 15
    assert log.metrics["shield_interventions"] == 0


def test_rule_policy_deadlocks_in_a_corridor_swap_and_no_progress_fires():
    """Two robots swapping ends of a one-cell-wide corridor cannot pass; the greedy rule
    walks them together and then waits forever, which the no-progress check reports."""
    corridor = open_grid(12, 1)
    log = run_online(corridor, _scenario({"A": (0, 0), "B": (11, 0), "C": (6, 0)},
                                         {"A": (11, 0), "B": (0, 0), "C": (6, 0)}),
                     RulePolicy(), "rule")
    m = log.metrics
    assert not m["success"] and m["failure"] == "no_progress"
    assert m["shield_interventions"] > 0 and m["violations"] == 0
    assert log.of_type("no_progress")


# ----------------------------------------------------------------- command line
@pytest.mark.parametrize("method", ["cbs_adg", "rule"])
def test_runner_writes_one_full_episode_log(tmp_path, method):
    starts, goals = SMALL_CASES[1]
    scenario = _scenario(starts, goals, [DelayEvent("A", 3, 5)])
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario.to_dict()))
    out = tmp_path / "log.json"
    assert runner.main(["--scenario", str(path), "--method", method, "--out", str(out)]) in (0, 1)
    log = EventLog.from_dict(json.loads(out.read_text()))
    assert log.meta["method"] == method and log.meta["variant"] == "delay"
    assert log.meta["map_sha256"] == real_grid().meta.map_sha256
    assert {"start", "arrive"} <= {e["type"] for e in log.events}
    assert {"success", "failure", "makespan_exec", "soc_exec", "min_sep_m", "delays_fired"} <= set(log.metrics)


def test_cbs_adg_parks_a_robot_that_never_moves():
    """S1: the third robot's plan has no moves; it must still count as arrived."""
    starts = {"A": (15, 10), "B": (8, 14), "C": (20, 5)}
    goals = {"A": (8, 14), "B": (15, 10), "C": (20, 5)}
    log = run_cbs_adg(real_grid(), _scenario(starts, goals), use_delays=False)
    m = log.metrics
    assert m["success"] and (m["makespan_exec"], m["soc_exec"]) == (m["makespan_nominal"], m["soc_nominal"])
