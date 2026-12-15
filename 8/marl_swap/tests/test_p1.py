"""P1. Keep a sensor-only exchange reproducible without Gazebo or ROS."""
import json
import math
from types import SimpleNamespace

import pytest
import yaml

from marl_swap import gazebo_run as gz, manual_swap as ms, ros2_executor as rx
from marl_swap.kinematic import KinematicWorld, simulate
from scripts.sim_configuration import rviz_configuration


@pytest.fixture(scope="module")
def grid():
    return rx.ArenaGrid.load(rx.DEFAULT_OUT)


def pair():
    return rx.Scenario("pair", "manual", 0, {"A": (8, 14), "B": (12, 10)},
                       {"A": (12, 10), "B": (8, 14)}, {"A": 10, "B": -27})


def test_sensor_exchange_finishes_without_any_truth_samples(grid):
    class Sensors(KinematicWorld):
        def observe(self):
            samples = super().observe()
            for sample in samples.values():
                sample.truth_xy = None
            return samples
    task = pair()
    dispatch, _ = rx.make_dispatch(grid, task, "cbs_adg")
    ctrl = rx.Controller(grid, task, dispatch, sensor_only=True)
    result = simulate(ctrl, Sensors(grid, task)).metrics()
    assert result["success"], result
    assert result["min_estimated_sep_m"] > 0.34
    assert result["contacts"] is None and result["truth_goals_ok"] is None


def test_sensor_guard_cancels_even_without_truth(grid):
    task = pair()
    ctrl = rx.Controller(grid, task, rx.make_dispatch(grid, task, "rule")[0], sensor_only=True)
    obs = {n: rx.Observation(xy, 0, 0) for n, xy in zip("AB", [(1., 1.), (1.33, 1.)])}
    assert ctrl.step(0., obs) == [rx.Command("cancel_all")]
    assert ctrl.metrics()["estops"] == 1


def test_sensor_settling_uses_odometry_and_rechecks_tf(grid):
    task = pair()
    task.goals.update(task.starts)
    ctrl = rx.Controller(grid, task, rx.make_dispatch(grid, task, "rule")[0], sensor_only=True)
    obs = {n: rx.Observation(grid.to_map(grid.center(c)), 0, 0) for n, c in task.starts.items()}
    obs["A"].linear = 0.1
    ctrl.step(0., obs)
    ctrl.step(2., obs)
    assert not ctrl.done
    obs["A"].linear = 0.
    obs["A"].pose_xy = obs["A"].pose_xy[0]+0.09, obs["A"].pose_xy[1]
    ctrl.step(3., obs)
    ctrl.step(4.1, obs)
    assert ctrl.failure == "goal_mismatch"


@pytest.mark.parametrize("age", [1., -2., math.nan])
def test_bad_odometry_during_first_move_stops_immediately(grid, age):
    task = pair()
    ctrl = rx.Controller(grid, task, rx.make_dispatch(grid, task, "rule")[0], sensor_only=True)
    obs = {n: rx.Observation(grid.to_map(grid.center(c)), 0, 0) for n, c in task.starts.items()}
    assert ctrl.step(0., obs)
    obs["A"].odom_age = age
    assert ctrl.step(0.2, obs) == [rx.Command("cancel_all")]


def test_no_truth_required_for_sensor_readiness():
    io = rx.RosIO.__new__(rx.RosIO)
    io.sensor_only, io.clients, io.node = True, {}, None
    io.rclpy = SimpleNamespace(spin_once=lambda *a, **k: None)
    io.observe = lambda: {"A": rx.Observation((1., 1.), 0, 0)}
    io.wait_ready(timeout=0.01)
    io.sensor_only = False
    with pytest.raises(RuntimeError):
        io.wait_ready(timeout=0.01)


def test_custom_cells_use_map_transform_and_sort_by_name():
    args = gz.options(["--domain", "87", "--start", "B,8,5,42", "--start", "A,8,17,-90", "--dry-run"])
    assert args.manual_localisation and args.dry_run and args.sensor_only
    values = yaml.safe_load(args.spawn_yaml)
    assert [v["robot_name"] for v in values] == ["tb_lab8_a", "tb_lab8_b"]
    assert values[0]["x"] == pytest.approx(0.965)
    assert values[0]["y"] == pytest.approx(2.325)
    assert values[1]["yaw"] == pytest.approx(math.radians(42), abs=0.0001)


def test_map_coordinates_preserve_actual_spawn_and_heading():
    args = gz.options(["--domain", "87", "--start-map", "A,0.975,2.325,33.5",
                       "--start-map", "B,0.965,0.525,90", "--start-map", "C,2.315,0.525,0"])
    values = yaml.safe_load(args.spawn_yaml)
    assert len(values) == 3 and values[0]["x"] == 0.975
    assert values[0]["yaw"] == pytest.approx(math.radians(33.5))


@pytest.mark.parametrize("args", [
    ["--start", "A,8,17,0"], ["--start", "A,8,17,0", "--start", "A,8,5,0"],
    ["--start", "A,8,17,0", "--start", "B,8,18,0"],
    ["--start", "A,8,17,0", "--start", "B,0,0,0"],
    ["--start", "A,8,17,0", "--start", "B,8,5,nan"],
    ["--start", "A,8,17,0", "--start", "B,8,5,0", "--robots", "3"],
    ["--start-map", "A,0.965,2.325,0", "--start-map", "B,inf,0.525,0"],
    ["--start", "A,8,17,0", "--start", "B,8,5,0", "--scenario", "other"],
])
def test_invalid_spawns_rejected_before_simulation(args):
    with pytest.raises(SystemExit):
        gz.options(["--domain", "87", *args])


def test_cbs_preview_uses_nav_waypoints(grid):
    from marl_swap.preview import preview_data
    task = pair()
    dispatch, _ = rx.make_dispatch(grid, task, "cbs_adg")
    data = preview_data(grid, task, dispatch.paths, "cbs_adg")
    assert data["planner"] == "cbs_adg"
    assert not preview_data(grid, task, dispatch.paths, "cbs_adg")["reference_only"]
    assert data["cells"]["A"][0] == (8, 14)
    assert data["cells"]["A"][-1] == (12, 10)
    assert data["waypoints_m"]["A"][-1] == pytest.approx((1.565, 1.275))
    vm = rviz_configuration(rx.LAB8, rx.ROBOTS, manual=True)["Visualization Manager"]
    assert any(d["Class"].endswith("/MarkerArray") and d["Topic"]["Value"] == "/swap/preview"
               and d["Topic"]["Durability Policy"] == "Transient Local" for d in vm["Displays"])


def test_dry_run_plans_without_nav_or_motion_and_replans(grid, tmp_path, monkeypatch):
    task = pair()
    moved = rx.Scenario("pair", "manual", 0, {"A": (8, 15), "B": (12, 10)},
                        {"A": (12, 10), "B": (8, 15)}, task.yaw_deg)
    def forbidden(*args, **kwargs):
        pytest.fail("Dry run attempted to start Nav2 or dispatch")
    class DryIO:
        def __init__(self, grid, names, **kwargs):
            assert kwargs["dry_run"]
        run = wait_ready = apply = forbidden
        def close(self):
            pass
    tasks = iter([task, moved, moved])
    class Localised:
        def __init__(self, io):
            self.timer = SimpleNamespace(cancel=lambda: None)
        def wait(self, **kwargs):
            s = next(tasks)
            return s, {n: SimpleNamespace(xy=grid.to_map(grid.center(c)), yaw=0.) for n,c in s.starts.items()}
    previews = []
    monkeypatch.setattr(rx.CbsPlanner, "plan", forbidden)
    monkeypatch.setattr(rx, "RosIO", DryIO)
    monkeypatch.setattr(ms, "ManualPoses", Localised)
    monkeypatch.setattr(ms, "publish_preview", lambda io, data: previews.append(data))
    assert ms.run_manual(["A","B"], "rule", tmp_path, forbidden, dry_run=True) == 0
    assert [p["cells"]["A"][0] if p else None for p in previews] == [(8, 14), None, (8, 15), None]
    report = json.loads((tmp_path/"preview.json").read_text())
    assert report["dry_run"] and report["reference_only"]
    assert report["planner"] == "rule" and "preflight_cbs" not in report
    assert report["cells"]["B"][-1] == [8, 15]
    assert not (tmp_path/"result.json").exists()


def test_map_check_rejects_changed_obstacles_and_origin():
    import numpy as np
    from marl_swap.grid_builder import read_pgm
    pgm = read_pgm(rx.LAB8/"maps/sim_arena/arena_real_1cm.pgm")[::-1]
    values = np.where(pgm == 254, 0, np.where(pgm == 0, 100, -1)).ravel()
    origin = SimpleNamespace(position=SimpleNamespace(x=-0.3, y=-0.3),
                             orientation=SimpleNamespace(w=1, x=0, y=0, z=0))
    msg = SimpleNamespace(info=SimpleNamespace(width=378, height=360, resolution=0.01, origin=origin),
                          header=SimpleNamespace(frame_id="map"), data=values)
    assert ms.matches_arena(msg, "sim")
    origin.position.x += 0.1
    assert not ms.matches_arena(msg, "sim")
    origin.position.x = -0.3
    values[0] = 100
    assert not ms.matches_arena(msg, "sim")


def test_optional_gazebo_guard_cannot_supply_sensor_success(grid):
    task = pair()
    task.goals.update(task.starts)
    ctrl = rx.Controller(grid, task, rx.make_dispatch(grid, task, "rule")[0], sensor_only=True)
    obs = {n: rx.Observation(grid.to_map(grid.center(c)), 0, 0) for n,c in task.starts.items()}
    audit = {n: rx.Observation(None, 0, 0, o.pose_xy) for n,o in obs.items()}
    obs['A'].pose_xy = (1., 2.)
    ctrl.step(0., obs, audit=audit)
    ctrl.step(1.1, obs, audit=audit)
    assert ctrl.failure == "goal_mismatch" and ctrl.metrics()["truth_goals_ok"]
    ctrl = rx.Controller(grid, task, rx.make_dispatch(grid, task, "rule")[0], sensor_only=True)
    audit['A'].truth_xy = audit['B'].truth_xy
    assert ctrl.step(0., obs, audit=audit) == [rx.Command("cancel_all")]


def test_off_centre_spawn_too_close_to_f1_wall_is_refused():
    # Inside 6 cm of (5,5), but only 12.5 cm from the y=0.70 wall.
    with pytest.raises(ValueError, match="wall"):
        gz.custom_spawn(["A,0.515,0.575,90", "B,0.965,2.325,-90"], metres=True)


def test_no_motion_interface_available_in_dry_run():
    io = rx.RosIO.__new__(rx.RosIO)
    io.dry_run = True
    with pytest.raises(RuntimeError, match="Dry run"):
        io.apply([rx.Command("follow", "A")])


@pytest.mark.parametrize("method", ["cbs_adg", "rule", "dqn"])
def test_manual_launcher_preserves_dry_run_through_to_io(method):
    args = gz.options(["--domain", "87", "--robots", "3", "--dry-run", "--method", method])
    assert args.dry_run and args.manual_localisation and args.sensor_only
    assert args.names == ["A", "B", "C"] and args.method == method


def test_odometry_uses_acquisition_time_when_sensor_only():
    io = rx.RosIO.__new__(rx.RosIO)
    io.now, io.odom_at, io.odom = lambda: 11., {}, {}
    msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=200_000_000)))
    io.sensor_only = True
    io._odometry("A", msg)
    assert io.odom_at["A"] == pytest.approx(10.2)
    io.sensor_only = False
    io._odometry("A", msg)
    assert io.odom_at["A"] == 11.


@pytest.mark.parametrize("method", ["dqn", "rule", "rule_detour"])
def test_online_preview_no_cbs_no_dispatch_state_leak(grid, monkeypatch, method):
    monkeypatch.setattr(rx.CbsPlanner, "plan", lambda *a: pytest.fail("unexpected CBS"))
    task, _ = rx.load_scenario(rx.LAB8 / "marl_swap/data/test_S1.json", "S1-0038")
    live, info, data = ms.prepare_preview(grid, task, method)
    assert data["planner"] == method and data["reference_only"]
    assert "preflight_cbs" not in info
    assert not live.decision_ms and not getattr(live, "visited", None)
    assert rx.plan_violation(grid, data["cells"]) is None
    pred = info["prediction"]
    assert pred == data["prediction"]
    assert len(data["cells"]["A"]) == pred["ticks"]+1
    if method == "dqn":
        assert pred["success"] and pred["ticks"] == 13
        assert all(data["cells"][n][-1] == c for n,c in task.goals.items())
    if method == "rule":
        assert not pred["success"] and pred["failure"] == "timeout"


def test_failed_prediction_keeps_actual_goal_markers(grid):
    task, _ = rx.load_scenario(rx.LAB8 / "marl_swap/data/test_S1.json", "S1-0062")
    _, _, data = ms.prepare_preview(grid, task, "dqn")
    assert data["prediction"]["failure"] == "timeout"
    assert data["cells"]["A"][-1] != task.goals["A"]
    assert data["goals_m"]["A"] == rx.nav_waypoint(grid, task.goals["A"])


def test_real_method_is_preview_only():
    from marl_swap.real_run import options
    args = ["--domain", "43", "--robots", "tb_alpha", "tb_beta"]
    assert options(args).method == "cbs_adg"
    assert options(args + ["--method", "dqn"]).method == "dqn"
    with pytest.raises(SystemExit):
        options(args + ["--method", "follow"])
