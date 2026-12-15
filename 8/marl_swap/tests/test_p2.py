"""Reproducible simulation batches and the hardware localisation boundary."""
import json
import math
import pytest
from marl_swap import ros2_executor as rx, gazebo_run as gz


def test_sampled_swaps_are_reproducible_valid_and_cover_both_sizes():
    from marl_swap.swap_batch import sample
    g = rx.ArenaGrid.load(rx.DEFAULT_OUT)
    cases = sample(g, seed=82, per_size=6)
    assert len(cases) == 12 and len({s.id for s in cases}) == len(cases)
    assert cases == sample(g, seed=82, per_size=6)
    assert cases != sample(g, seed=84, per_size=6)
    assert sum(len(s.starts) == 2 for s in cases) == 6
    for s in cases:
        assert set(s.starts.values()) <= g.cells
        assert s.goals["A"] == s.starts["B"]
        assert s.goals["B"] == s.starts.get("C", s.starts["A"])
        if "C" in s.starts:
            assert s.goals["C"] == s.starts["A"]
        assert all(math.dist(g.center(a), g.center(b)) >= 0.38
                   for a in s.starts.values() for b in s.starts.values() if a != b)
        assert len(set(s.starts.values())) == len(s.starts)


def test_batch_retains_failed_trials(tmp_path):
    from marl_swap.swap_batch import run_batch
    def fail(scenario, folder):
        raise RuntimeError("CBS gave no plan")
    rows = run_batch(82, 1, tmp_path/"test", fail)
    assert len(rows) == 2 and not any(r["success"] for r in rows)
    assert json.loads((tmp_path/"test"/"summary.json").read_text())["successes"] == 0
    assert len(list((tmp_path/"test").glob("*/scenario.json"))) == 2


def test_gazebo_replay_kept_separate_from_manual_and_dry_run():
    args = ["--domain", "87", "--out-dir", "test", "--scenario", "marl_swap/data/scenario_swap2.json",
            "--sensor-replay"]
    assert not gz.options(args).manual_localisation
    for option in ("--dry-run", "--manual-localisation", "--sensor-only"):
        with pytest.raises(SystemExit):
            gz.options([*args, option])


def test_real_entry_uses_unique_explicit_robot_names_and_never_sim_time():
    from marl_swap.real_run import options, launch_args
    args = options(["--domain", "43", "--robots", "tb_alpha", "tb_beta"])
    cfg = launch_args(args, "localise")
    assert "use_sim_time:=false" in cfg and "manual_localisation:=true" in cfg
    assert "robot_names:=tb_alpha,tb_beta" in cfg
    assert "use_sim_time:=false" in launch_args(args, "rviz")
    with pytest.raises(ValueError):
        launch_args(args, "nav")
    for robots in (["a","b"], ["tb_alpha", "tb_alpha"], ["tb_alpha"], ["tb_alpha","tb_b","tb_c","tb_d"]):
        with pytest.raises(SystemExit):
            options(["--domain","43","--robots", *robots])


def test_real_entry_rejects_gazebo_clock_and_duplicate_localisation():
    from marl_swap.real_run import check_graph
    class Graph:
        publishers = set()
        def count_publishers(self, topic):
            return int(topic in self.publishers)
    graph = Graph()
    for topic in ("/clock", "/map", "/tb_alpha/amcl_pose", "/tb_beta/amcl_pose"):
        graph.publishers = {topic}
        with pytest.raises(RuntimeError):
            check_graph(graph, ["tb_alpha", "tb_beta"])


def test_parallel_batch_keeps_all_trial_ids_and_counts(tmp_path):
    from marl_swap.swap_batch import run_batch
    rows = run_batch(82, 2, tmp_path/"batch", trivial_result, workers=2)
    assert sorted(r["id"] for r in rows) == ["swap2-001","swap2-002","swap3-001","swap3-002"]
    assert sum(r["success"] for r in rows) == 2


def trivial_result(scenario, out):
    if len(scenario.starts) == 3:
        raise RuntimeError("unavailable")
    return {"success": True}


def test_hardware_cannot_create_motion_interfaces():
    with pytest.raises(ValueError, match="dry.run"):
        rx.RosIO(None, ["A","B"], real_names={"A":"tb_ada","B":"tb_bob"})


def test_sensor_replay_uses_gazebo_only():
    from marl_swap.real_run import options
    for opt in ("--execute", "--sensor-replay", "--gui"):
        with pytest.raises(SystemExit):
            options(["--domain","44","--robots","tb_a","tb_b",opt])


def test_replay_waits_for_continuous_fresh_tf_before_first_move():
    from types import SimpleNamespace
    io = rx.RosIO.__new__(rx.RosIO)
    io.sensor_only, io.node, io.clients = True, None, {}
    ticks = []
    io.rclpy = SimpleNamespace(spin_once=lambda *a, **k: ticks.append(len(ticks)))
    io.now = lambda: 0.1*len(ticks)
    io.observe = lambda: {"A": rx.Observation((1., 1.), 0.75 if len(ticks) < 6 else 0.04, 0.01)}
    io.wait_ready(timeout=0.05, warmup_s=1.)
    assert len(ticks) >= 16


def test_network_profile_checks_hardware_before_discovery(monkeypatch, tmp_path):
    from marl_swap import real_run

    calls = []
    monkeypatch.setenv("MAS_NETWORK", "zenoh")
    monkeypatch.setenv("ROS_DOMAIN_ID", "42")
    monkeypatch.setenv("MAS_ROBOTS", "tb_a tb_b tb_c")
    monkeypatch.setattr(real_run.os, "environ", dict(real_run.os.environ))
    def hardware_check(cmd, **kw):
        calls.append(cmd)
        return real_run.subprocess.CompletedProcess(cmd, 0, stdout="Ready")
    monkeypatch.setattr(real_run.subprocess, "run", hardware_check)

    def discover(names):
        assert names == ["tb_a", "tb_b", "tb_c"]
        assert calls == [["make", "check-hardware"]]
        raise RuntimeError("end of preflight")

    monkeypatch.setattr(real_run, "discover", discover)
    args = ["--out-dir", str(tmp_path / "preview"), "--domain", "42", "--robots"]
    with pytest.raises(RuntimeError, match="Robot names"):
        real_run.main(args + ["tb_b", "tb_a", "tb_c"])
    assert not calls
    with pytest.raises(RuntimeError, match="end of preflight"):
        real_run.main(args + ["tb_a", "tb_b", "tb_c"])
