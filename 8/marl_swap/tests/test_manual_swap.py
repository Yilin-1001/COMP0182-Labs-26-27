"""Manual Gazebo mode must not use spawn coordinates or publish premature motions."""
import math
from dataclasses import replace
from pathlib import Path

import pytest

from marl_swap import gazebo_run as gz
from marl_swap import ros2_executor as rx
from scripts.sim_configuration import rviz_configuration

LAB = Path(__file__).parents[2]


def test_rviz_manual_only_keeps_one_pose_tool_and_per_robot_localisation():
    names = {"A": "tb_lab8_a", "B": "tb_lab8_b"}
    auto = rviz_configuration(LAB, names)["Visualization Manager"]
    assert not any(t["Class"].endswith("SetInitialPose") for t in auto["Tools"])
    manual = rviz_configuration(LAB, names, manual=True)["Visualization Manager"]
    tools = [t for t in manual["Tools"] if t["Class"].endswith("SetInitialPose")]
    assert [t["Topic"]["Value"] for t in tools] == ["/swap/initialpose"]
    scans = [d for d in manual["Displays"] if d["Class"].endswith("/LaserScan")]
    assert len({d["Color"] for d in scans}) == 2
    assert all(d["Color Transformer"] == "FlatColor" for d in scans)
    topics = [d["Topic"]["Value"] for d in manual["Displays"] if "Topic" in d]
    # Humble ParticleCloud crashes at shutdown after displaying particles on this setup.
    assert not any(d["Class"].endswith("/ParticleCloud") for d in manual["Displays"])
    for ns in names.values():
        assert f"/{ns}/amcl_pose" in topics and f"/{ns}/scan" in topics
    assert not any("lab8_c" in topic for topic in topics)


@pytest.fixture
def grid():
    return rx.ArenaGrid.load(rx.DEFAULT_OUT)


def reading(g, cell):
    from marl_swap.manual_swap import Estimate
    xy = g.to_map(g.center(cell))
    return Estimate(xy=xy, yaw=math.pi/2, tf_age=0.05, odom_age=0.02, amcl_age=0.3,
                    variance=(0.001, 0.001, 0.005), stable=True)


@pytest.mark.parametrize("count", [2, 3])
def test_goals_rotate_the_current_map_poses_in_robot_order(grid, count):
    from marl_swap.manual_swap import live_scenario
    starts = dict(list({"A": (8, 5), "B": (8, 17), "C": (17, 5)}.items())[:count])
    poses = {n: reading(grid, c) for n, c in reversed(starts.items())}
    s = live_scenario(grid, poses)
    assert s.starts == starts and list(s.starts) == list(starts)
    assert s.goals == ({"A": (8, 17), "B": (8, 5)} if count == 2 else
                       {"A": (8, 17), "B": (17, 5), "C": (8, 5)})
    assert s.yaw_deg["A"] == 90 and not s.delays


@pytest.mark.parametrize("change", [
    {"xy": None}, {"xy": (0, 0)}, {"xy": (math.nan, 0)}, {"yaw": math.inf},
    {"tf_age": 2}, {"odom_age": 1}, {"amcl_age": 10}, {"stable": False},
    {"variance": (0.1, 0, 0)}, {"variance": (0, 0, 0.9)}, {"variance": (0, -1, 0)},
    {"variance": (math.nan, 0, 0)}, {"variance": None},
])
def test_one_bad_pose_blocks_the_whole_swap(grid, change):
    from marl_swap.manual_swap import live_scenario
    with pytest.raises(ValueError, match="B"):
        live_scenario(grid, {"A": reading(grid, (8, 17)), "B": replace(reading(grid, (8, 5)), **change)})


def test_pair_must_have_both_discrete_and_measured_clearance(grid):
    from marl_swap.manual_swap import live_scenario
    a, b = reading(grid, (8, 5)), reading(grid, (8, 8))
    with pytest.raises(ValueError):
        live_scenario(grid, {"A": a, "B": reading(grid, (8, 6))})
    with pytest.raises(ValueError):
        live_scenario(grid, {"A": replace(a, xy=(a.xy[0], a.xy[1]+0.05)),
                             "B": replace(b, xy=(b.xy[0], b.xy[1]-0.05))})


def test_pose_selection_can_correct_one_robot_without_reseeding_others():
    from marl_swap.manual_swap import Selection
    sel = Selection(["A", "B", "C"])
    assert sel.take() == "A"
    sel.select("A")
    assert sel.take() == "A"
    assert sel.take() == "B"
    assert sel.take() == "C"
    assert sel.take() is None
    sel.select("B")
    assert sel.take() == "B" and sel.take() is None
    with pytest.raises(ValueError):
        sel.select("D")


def test_default_manual_scenarios_and_cli_options():
    pair = gz.options(["--domain", "87", "--manual-localisation", "--robots", "2"])
    assert pair.method == "cbs_adg" and pair.scenario.endswith("scenario_swap2.json")
    triple = gz.options(["--domain", "87", "--manual-localisation", "--robots", "3"])
    assert len(rx.load_scenario(Path(triple.scenario), triple.id)[0].starts) == 3
    with pytest.raises(SystemExit):
        gz.options(["--domain", "87", "--manual-localisation", "--method", "follow"])


def test_gazebo_10hz_clock_skew_is_not_stale_or_unbounded(grid):
    from marl_swap.manual_swap import checked_cell
    a = reading(grid, (8, 5))
    assert checked_cell(grid, "A", replace(a, tf_age=-0.098, odom_age=-0.098)) == (8, 5)
    with pytest.raises(ValueError, match="TF"):
        checked_cell(grid, "A", replace(a, tf_age=-1))


def test_confirmation_requires_visible_ready_then_new_feedback(grid, monkeypatch):
    from types import SimpleNamespace
    from marl_swap import manual_swap as ms

    estimates = {"A": reading(grid, (8, 17)), "B": reading(grid, (8, 5))}
    scenario = ms.live_scenario(grid, estimates)
    poses = ms.ManualPoses.__new__(ms.ManualPoses)
    poses.selection = ms.Selection(estimates)
    poses.selection.take()
    poses.selection.take()
    ticks = []
    def spin(*args, **kwargs):
        ticks.append(len(ticks) + 1)
        poses.history = {n: [(ticks[-1],)] for n in estimates}
    ros = SimpleNamespace(ok=lambda: len(ticks) < 10, spin_once=spin)
    poses.io = SimpleNamespace(robots=estimates, node=None, now=lambda: len(ticks), rclpy=ros)
    poses.snapshot = lambda: (scenario, estimates)
    monkeypatch.setattr(ms, "time", SimpleNamespace(monotonic=lambda: len(ticks)))
    monkeypatch.setattr(ms, "select", SimpleNamespace(select=lambda *a: (len(ticks) in (1, 4),)))
    monkeypatch.setattr(ms.sys, "stdin", SimpleNamespace(readline=lambda: "\n"))
    assert poses.wait(confirm=scenario) == (scenario, estimates)
    assert len(ticks) >= 5  # Enter on the first poll was queued before READY, not consent.


def test_manual_invalid_cbs_plan_blocks_motion(grid, tmp_path, monkeypatch):
    from unittest.mock import ANY, Mock
    from marl_swap import manual_swap as ms

    scenario = ms.live_scenario(grid, {"A": reading(grid, (8, 17)), "B": reading(grid, (8, 5))})
    io, poses = Mock(), Mock()
    poses.wait.return_value = (scenario, {})
    planner = Mock(return_value=(None, {"nominal_valid": False}))
    monkeypatch.setattr(rx, "RosIO", lambda *a, **kw: io)
    monkeypatch.setattr(ms, "ManualPoses", lambda _: poses)
    monkeypatch.setattr(rx, "make_dispatch", planner)
    with pytest.raises(RuntimeError, match="Invalid CBS plan"):
        ms.run_manual(["A", "B"], "cbs_adg", tmp_path, start_nav=lambda: None)
    planner.assert_called_once_with(ANY, scenario, "cbs_adg")
    io.run.assert_not_called()
    io.close.assert_called_once()


def test_reseeding_a_robot_invalidates_its_old_localisation_only():
    from collections import deque
    from types import SimpleNamespace
    from unittest.mock import Mock
    from marl_swap import manual_swap as ms

    poses = ms.ManualPoses.__new__(ms.ManualPoses)
    poses.io = SimpleNamespace(now=lambda: 42)
    poses.selection = ms.Selection(["A", "B"])
    poses.selection.take()
    poses.selection.take()
    poses.selection.select("B")
    poses.seeds = {"A": 1, "B": 2}
    poses.history = {"A": deque([1]), "B": deque([2])}
    poses.enabled = True
    poses.publishers = {"A": Mock(), "B": Mock()}
    msg = SimpleNamespace(header=SimpleNamespace(frame_id="map"),
                          pose=SimpleNamespace(covariance=[0.0] * 36))
    poses.route(msg)
    poses.route(msg)  # No robot selected any more.
    assert poses.seeds == {"A": 1, "B": 42}
    assert list(poses.history["A"]) == [1] and not poses.history["B"]
    poses.publishers["A"].publish.assert_not_called()
    poses.publishers["B"].publish.assert_called_once_with(msg)


@pytest.mark.parametrize("method", ["dqn", "rule", "rule_detour"])
def test_invalid_online_prediction_blocks_motion(grid, tmp_path, monkeypatch, method):
    from unittest.mock import Mock
    from marl_swap import manual_swap as ms

    scenario = ms.live_scenario(grid, {"A": reading(grid, (8, 17)), "B": reading(grid, (8, 5))})
    io, poses = Mock(), Mock()
    poses.wait.return_value = (scenario, {})
    monkeypatch.setattr(rx, "RosIO", lambda *a, **kw: io)
    monkeypatch.setattr(ms, "ManualPoses", lambda _: poses)
    monkeypatch.setattr(rx, "plan_violation", lambda *a: (0, "invalid"))
    with pytest.raises(RuntimeError, match="Invalid online prediction"):
        ms.run_manual(["A", "B"], method, tmp_path, start_nav=lambda: None)
    io.run.assert_not_called()
    io.close.assert_called_once()
