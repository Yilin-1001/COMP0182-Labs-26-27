"""PLAN step 6: the ROS executor's Controller, driven offline by the kinematic stand-in
for Nav2 (marl_swap.kinematic)."""

import json
import math
from functools import lru_cache

import pytest

from marl_swap import ros2_executor as rx
from marl_swap.benchmark import DATA_DIR
from marl_swap.env_2d import scenario_from_cells
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid
from marl_swap.kinematic import KinematicWorld, simulate
from marl_swap.model import DelayEvent, Status



@lru_cache(maxsize=1)
def grid():
    return ArenaGrid.load(DEFAULT_OUT)


def drive(controller, world, poke=None):
    return simulate(controller, world, poke=poke)


def _scenario(starts, goals, delays=None):
    return scenario_from_cells("x", starts, goals, delays)


CASE = ({"A": (15, 10), "B": (8, 14), "C": (17, 13)}, {"A": (8, 14), "B": (17, 13), "C": (15, 10)})


def test_cbs_adg_runs_the_plan_safely():
    g = grid()
    scenario = _scenario(*CASE)
    dispatch, info = rx.make_dispatch(g, scenario, "cbs_adg")
    c = drive(rx.Controller(g, scenario, dispatch), KinematicWorld(g, scenario))
    m = c.metrics()
    assert m["success"], (m, c.log.of_type("estop"))
    assert m["min_sep_m"] >= 0.34 - 1e-6 and m["violations"] == 0 and m["contacts"] == 0
    assert all(s.status is Status.PARKED for s in c.core.robots.values())
    assert info["nominal_valid"] and sum(m["moves"].values()) == sum(
        len(n) for n in dispatch.adg.by_robot.values())
    assert not c.log.of_type("adg_mismatch")


def test_a_robot_starting_at_its_goal_counts_as_arrived_at_zero():
    g = grid()
    scenario = _scenario({"A": (15, 10), "B": (8, 14), "C": (17, 13)}, {"A": (8, 14), "B": (15, 10), "C": (17, 13)})
    for method in ("cbs_adg", "rule"):
        dispatch, _ = rx.make_dispatch(g, scenario, method)
        m = drive(rx.Controller(g, scenario, dispatch), KinematicWorld(g, scenario)).metrics()
        assert m["success"] and m["moves"]["C"] == 0, (method, m)
        assert m["makespan_exec_s"] > 0 and m["soc_exec_s"] >= m["makespan_exec_s"]


def test_online_dispatch_offers_only_joint_actions_the_executor_accepts():
    """In ROS the executor keeps min_sep + LOCALISATION_MARGIN_M from moving robots, so the
    online policy's A_valid must use the same separation (a rule run once chose a move
    0.36 m from a moving robot's sweep and the executor rejected it). B moves north with its
    pose 3 cm west of the centre; C's move (7,3)->(7,4) would pass 0.3625 m from it."""
    from marl_swap.model import Action, Move
    from marl_swap.tests.support import open_grid
    g = open_grid(12, 12)
    scenario = _scenario({"A": (0, 11), "B": (5, 5), "C": (7, 3)}, {"A": (0, 11), "B": (5, 6), "C": (7, 6)})

    class Spy:
        def decide(self, grid_, states, valid):
            self.valid = valid
            return valid[0]

    spy = Spy()
    c = rx.Controller(g, scenario, rx.OnlineDispatch(g, spy, "spy"), walls=[])
    assert c.core.submit({"B": Move((5, 5), (5, 6))}).accepted
    centre = g.center((5, 5))
    c.core.update_pose("B", (centre[0] - 0.03, centre[1]), 0.0)
    c.dispatch.requests(c)
    assert {"A": Action.WAIT, "B": Action.N, "C": Action.N} not in spy.valid
    assert {"A": Action.WAIT, "B": Action.N, "C": Action.WAIT} in spy.valid
    for joint in spy.valid:
        moves = {n: Move(st.cell, joint[n].apply(st.cell)) for n, st in c.core.robots.items()
                 if st.status is Status.IDLE and joint[n] is not Action.WAIT}
        assert c.core._check(moves) is None, joint


def test_frozen_dqn_runs_safely_through_the_executor():
    g = grid()
    for delays in (None, [DelayEvent("B", 0, 3, 0.5)]):
        scenario = _scenario(*CASE, delays)
        dispatch, _ = rx.make_dispatch(g, scenario, "dqn")
        c = drive(rx.Controller(g, scenario, dispatch), KinematicWorld(g, scenario))
        m = c.metrics()
        assert m["success"] and m["violations"] == 0 and m["contacts"] == 0, m
        assert m["min_sep_m"] >= 0.34 and m["decision_ms_mean"] is not None


def test_online_dispatch_decides_at_tick_barriers_like_the_2d_env():
    """After a decision the policy is not asked again until every robot that was moving has
    arrived (or TICK_TIMEOUT_S passed); waits count decisions; an all-wait decision with
    nobody moving is retried after one T_step."""
    from marl_swap.model import Action
    g = grid()
    scenario = _scenario(*CASE)

    class Script:
        def __init__(self):
            self.calls = 0

        def decide(self, grid_, states, valid):
            self.calls += 1
            if self.calls == 1:                       # A moves, B and C wait
                return next(j for j in valid if j["A"] is not Action.WAIT
                            and j["B"] is Action.WAIT and j["C"] is Action.WAIT)
            return next(j for j in valid if all(a in (Action.WAIT,) or s.status is not Status.IDLE
                                                 for a, s in zip(j.values(), states.values())))

    policy = Script()
    dispatch = rx.OnlineDispatch(g, policy, "script")
    c = rx.Controller(g, scenario, dispatch, walls=[])
    (batch,) = dispatch.requests(c)
    assert c.core.submit(batch).accepted and set(batch) == {"A"}
    assert c.core.robots["B"].wait_steps == 1 and c.core.robots["C"].wait_steps == 1
    for t in (0.5, 2.0, 4.0):                         # A still moving: the tick has not ended
        c.elapsed = t
        assert dispatch.requests(c) == [] and policy.calls == 1
    c.elapsed = rx.TICK_TIMEOUT_S + 0.1               # a slowed robot does not hold the tick forever
    dispatch.requests(c)
    assert policy.calls == 2 and c.core.robots["B"].wait_steps == 2
    assert c.core.robots["A"].status is Status.IN_TRANSIT
    c.core.mark_arrived("A")
    c.elapsed += 0.5
    dispatch.requests(c)                              # nobody moving and all wait: retry after T_step
    assert policy.calls == 3
    c.elapsed += 0.5
    dispatch.requests(c)
    assert policy.calls == 3
    c.elapsed += rx.T_STEP_S
    dispatch.requests(c)
    assert policy.calls == 4 and c.core.robots["A"].wait_steps == 2


def test_delay_slows_the_robot_for_delta_k_steps():
    g = grid()
    scenario = _scenario(*CASE, [DelayEvent("B", 0, 2, 0.5)])
    dispatch, _ = rx.make_dispatch(g, scenario, "cbs_adg")
    c = drive(rx.Controller(g, scenario, dispatch), KinematicWorld(g, scenario))
    on, off = c.log.of_type("delay_on"), c.log.of_type("delay_off")
    assert len(on) == len(off) == 1 and on[0]["robot"] == "B" and on[0]["data"]["progress"] >= 0.5
    assert off[0]["data"]["seconds"] == pytest.approx(2 * rx.T_STEP_S, abs=0.1)
    assert on[0]["data"]["percent"] == rx.delay_percent(on[0]["data"]["progress"], 2)
    assert c.metrics()["success"]


def test_scenario_h_with_fixed_requests_shows_the_slow_blocked_moving_pattern():
    g = grid()
    scenario, ref = rx.load_scenario(DATA_DIR / "scenario_h.json")
    gates = rx.h_gates(ref["paths"], scenario, ref["blocked"])
    dispatch, _ = rx.make_dispatch(g, scenario, "follow", ref["paths"], gates)
    # slow turns, as measured in Gazebo: the gates keep the pattern
    c = drive(rx.Controller(g, scenario, dispatch),
              KinematicWorld(g, scenario, turn={"A": 0.35, "B": 0.35, "C": 0.35}))
    m = c.metrics()
    assert m["success"] and m["violations"] == 0 and m["delays_fired"] == 1, (m, c.log.of_type("estop"))
    (on,), (off,) = c.log.of_type("delay_on"), c.log.of_type("delay_off")
    assert on["robot"] == "A" and tuple(map(tuple, on["data"]["edge"])) == scenario.delays[0].edge
    blocked = [e for e in c.log.of_type("block")
               if e["robot"] == "B" and "'A'" in e["data"]["reason"] and on["t"] <= e["t"] <= off["t"]]
    c_moves = [e for e in c.log.of_type("arrive") if e["robot"] == "C" and on["t"] <= e["t"] <= off["t"]]
    assert blocked and c_moves


def test_stale_pose_stops_everything():
    g = grid()
    scenario = _scenario(*CASE)
    dispatch, _ = rx.make_dispatch(g, scenario, "cbs_adg")
    world = KinematicWorld(g, scenario)

    def poke(t, w):
        w.tf_age = 2.0 if t > 8.0 else 0.0
    c = drive(rx.Controller(g, scenario, dispatch), world, poke=poke)
    assert c.failure == "estop" and "stale" in c.log.of_type("estop")[0]["data"]["reason"]
    assert world.stopped


def test_unconfirmed_arrival_is_resent_once_then_stops():
    g = grid()
    scenario = _scenario(*CASE)
    dispatch, _ = rx.make_dispatch(g, scenario, "cbs_adg")
    world = KinematicWorld(g, scenario, stop_short={"A": 0.08})
    c = drive(rx.Controller(g, scenario, dispatch), world)
    assert c.failure == "estop" and "not confirmed" in c.log.of_type("estop")[0]["data"]["reason"]


def test_truth_separation_below_the_circumcircles_stops_everything():
    g = grid()
    scenario = _scenario(*CASE)
    dispatch, _ = rx.make_dispatch(g, scenario, "cbs_adg")
    world = KinematicWorld(g, scenario)

    def poke(t, w):
        if t > 3.0:
            ax, ay = w.pose["A"]
            w.pose["C"] = (ax + 0.30, ay)
    c = drive(rx.Controller(g, scenario, dispatch), world, poke=poke)
    assert c.failure == "estop" and c.violations >= 1 and c.metrics()["min_sep_m"] < rx.ESTOP_M


def test_body_outline_wall_distance():
    wall = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.17), (0.0, 0.17)]
    above = rx.body_outline((0.5, 0.17 + 0.089 + 0.05), 0.0)       # 5 cm above the brick
    assert rx.polygon_distance(above, wall) == pytest.approx(0.05)
    facing_down = rx.body_outline((0.5, 0.17 + 0.038 + 0.02), -math.pi / 2)   # front 2 cm above
    assert rx.polygon_distance(facing_down, wall) == pytest.approx(0.02)
    assert rx.polygon_distance(rx.body_outline((0.5, 0.1), 0.0), wall) == 0.0


def test_spawn_file_places_robots_on_their_start_cells():
    g = grid()
    scenario, _ = rx.load_scenario(DATA_DIR / "scenario_h.json")
    text = rx.spawn_yaml(g, scenario)
    import yaml
    robots = yaml.safe_load(text)
    assert [r["robot_name"] for r in robots] == list(rx.ROBOTS.values())
    for r, name in zip(robots, rx.ROBOTS):
        assert (r["x"], r["y"]) == pytest.approx(g.to_map(g.center(scenario.starts[name])), abs=1e-4)
        assert math.degrees(r["yaw"]) % 360 == pytest.approx(scenario.yaw_deg[name] % 360, abs=1e-3)


def test_delay_percent_spreads_the_rest_of_the_edge_over_the_window():
    assert rx.delay_percent(0.25, 5) == pytest.approx(100 * 0.75 * 0.15 / (5 * rx.T_STEP_S) / 0.15, abs=0.01)
    assert rx.delay_percent(0.0, 1) == 20.0 and rx.delay_percent(0.9, 8) == 2.0


def test_adg_holds_are_logged_once_with_the_robots_waited_for():
    g = grid()
    scenario = _scenario(*CASE)
    dispatch, _ = rx.make_dispatch(g, scenario, "cbs_adg")
    c = drive(rx.Controller(g, scenario, dispatch), KinematicWorld(g, scenario))
    holds = [e for e in c.log.of_type("defer") if e["data"].get("by") == "adg"]
    assert holds and all(e["data"]["leaders"] and e["robot"] not in e["data"]["leaders"] for e in holds)


def test_f1_navigation_leaves_turning_room_without_moving_grid_goals():
    g = grid()
    for cell in g.cells:
        centre = g.to_map(g.center(cell))
        point = rx.nav_waypoint(g, cell)
        if cell in g.rooms["F1"] and cell[1] == 5:
            # The north wall is y=0.70. Allow a 15.24 cm turning circle,
            # 4 cm localisation error and at least 2 cm spare.
            assert 0.70 - point[1] >= 0.1524 + 0.04 + 0.02
            assert rx.goal_checker(g, cell) == "f1_goal_checker"
            assert math.dist(point, centre) + 0.02 <= rx.ARRIVAL_RADIUS_M + 1e-9
            assert g.cell_of(g.from_map(point)) == cell
        else:
            assert point == centre
            assert rx.goal_checker(g, cell) == "goal_checker"


def test_rule_detour_escapes_h_cycle_without_changing_rule():
    g = grid()
    scenario, _ = rx.load_scenario(DATA_DIR / "scenario_h.json")
    dispatch, _ = rx.make_dispatch(g, scenario, "rule_detour")
    c = drive(rx.Controller(g, scenario, dispatch, walls=[]), KinematicWorld(g, scenario))
    m = c.metrics()
    assert m["success"] and m["delays_fired"] == 1, m
    assert m["min_sep_m"] >= 0.34 and m["detours"] >= 1
    baseline, _ = rx.make_dispatch(g, scenario, "rule")
    assert baseline.method == "rule" and baseline.method != dispatch.method


def test_gazebo_cbs_records_200k_expansion_budget():
    g = grid()
    _, info = rx.make_dispatch(g, _scenario(*CASE), "cbs_adg")
    assert info["max_expansions"] == 200_000


def test_settled_goal_is_checked_against_gazebo_truth():
    g = grid()
    scenario = _scenario(CASE[0], CASE[0])
    dispatch, _ = rx.make_dispatch(g, scenario, "cbs_adg")
    c = rx.Controller(g, scenario, dispatch, walls=[])
    obs = KinematicWorld(g, scenario).observe()
    x, y = obs["A"].truth_xy
    obs["A"].truth_xy = (x + 0.08, y)
    c.step(1.0, obs)
    c.step(2.1, obs)
    assert c.done and c.failure == "goal_mismatch"


def test_shifted_paths_preserve_nominal_and_parallel_clearance():
    from marl_swap.geometry import segment_segment_distance, sync_min_distance

    g = grid()
    centre = {c: g.to_map(g.center(c)) for c in g.cells}
    point = {c: rx.nav_waypoint(g, c) for c in g.cells}
    edges = [(a, b) for a in g.cells for b in [a, *g.neighbours(a)]]
    walls = rx.load_walls()
    for a, b in edges:
        if point[a] == centre[a] and point[b] == centre[b]:
            continue
        for wall in walls:
            for p, q in zip(wall, wall[1:] + wall[:1]):
                assert segment_segment_distance(point[a], point[b], p, q) >= g.meta.r_wall
        for c, d in edges:
            for distance in (sync_min_distance, segment_segment_distance):
                if distance(centre[a], centre[b], centre[c], centre[d]) >= g.meta.min_sep:
                    assert distance(point[a], point[b], point[c], point[d]) >= g.meta.min_sep


@pytest.mark.parametrize("off_target", [False, True])
def test_startup_tf_gap_does_not_drop_once_only_nav_results(off_target):
    g = grid()
    scenario, ref = rx.load_scenario(DATA_DIR / "scenario_h.json")
    dispatch, _ = rx.make_dispatch(g, scenario, "follow", ref["paths"])
    c = rx.Controller(g, scenario, dispatch, walls=[])
    world = KinematicWorld(g, scenario)
    world.apply(c.step(0, world.observe()))
    world.advance(1.1)
    stale = world.observe()
    assert all(o.nav == "succeeded" for o in stale.values())
    stale["A"].pose_age = 1.2
    assert not c.step(1.1, stale)
    assert all(r.moves == 0 for r in c.robot.values())
    fresh = world.observe()
    assert all(o.nav is None for o in fresh.values())
    if off_target:
        fresh["A"].pose_xy = g.to_map(g.center(scenario.starts["A"]))
    commands = c.step(2, fresh)
    assert c.robot["B"].moves == c.robot["C"].moves == 1
    assert c.robot["A"].moves == (0 if off_target else 1)
    assert [cmd.robot for cmd in commands if cmd.kind == "follow"] == (["A"] if off_target else [])
    assert not c.step(2.1, fresh) and not c.done


def test_two_robot_swap_uses_only_the_pair_with_frozen_dqn():
    g = grid()
    scenario, _ = rx.load_scenario(DATA_DIR / "scenario_swap2.json")
    assert scenario.goals == {"A": scenario.starts["B"], "B": scenario.starts["A"]}
    robots = rx.spawn_yaml(g, scenario)
    assert robots.count("robot_name:") == 2 and "tb_lab8_c" not in robots
    dispatch, _ = rx.make_dispatch(g, scenario, "dqn")
    c = drive(rx.Controller(g, scenario, dispatch), KinematicWorld(g, scenario))
    assert c.metrics()["success"], c.metrics()
    assert set(c.robot) == {"A", "B"}
    assert all(len(row) == 1 + 2 * len(rx.TRACE_FIELDS) for row in c.trace)


def test_trace_records_heading_amcl_sigma_and_sent_command():
    g = grid()
    scenario = _scenario({"A": (15, 10), "B": (8, 14)}, {"A": (15, 10), "B": (8, 14)})
    c = rx.Controller(g, scenario, rx.make_dispatch(g, scenario, "rule")[0], sensor_only=True)
    obs = {n: rx.Observation(g.to_map(g.center(cell)), 0, 0) for n, cell in scenario.starts.items()}
    obs["A"].map_yaw, obs["A"].amcl_sigma, obs["A"].cmd = 1.5708, (0.012, 0.0533, 0.0623), (0.06, -0.3)
    c.step(1., obs)
    row = dict(zip(["t"] + [f"{n}_{k}" for n in c.robot for k in rx.TRACE_FIELDS], c.trace[-1]))
    assert (row["A_amcl_yaw"], row["A_sigma_y"], row["A_cmd_v"], row["A_cmd_w"]) == (1.5708, 0.0533, 0.06, -0.3)
    assert row["A_true_x"] is None and row["B_sigma_x"] is None and row["B_cmd_v"] is None


def test_amcl_sigma_from_covariance():
    assert rx.amcl_sigma(None) is None
    assert rx.amcl_sigma((0.0004, float("nan"), 0.)) is None
    assert rx.amcl_sigma((0.0004, 0.002836, -1e-9)) is None
    assert rx.amcl_sigma((0.0004, 0.0025, 0.01)) == pytest.approx((0.02, 0.05, 0.1))
