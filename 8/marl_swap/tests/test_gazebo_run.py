"""Readiness checks for the local Gazebo launcher, without ROS."""
from marl_swap.gazebo_run import ready


def test_waits_for_all_distinct_lifecycle_managers():
    lines = [f"[tb_lab8_{n}.lifecycle_manager_navigation]: Managed nodes are active" for n in "abc"]
    assert not ready("nav", "\n".join(lines[:2] + lines[:1]))
    assert ready("nav", "\n".join(lines))
    loc = "\n".join(lines).replace("navigation", "localisation")
    assert not ready("localise", loc)
    assert ready("localise", loc + "\n[lifecycle_manager_map]: Managed nodes are active")


def test_retry_only_before_first_command(monkeypatch):
    from types import SimpleNamespace
    from marl_swap import gazebo_run as gz
    calls = []

    def invoke(command):
        calls.append(command)
        return SimpleNamespace(returncode=75 if len(calls) == 1 else 1)

    monkeypatch.setattr(gz.subprocess, "run", invoke)
    assert gz.run_executor(["executor"]) == 1
    assert calls == [["executor"], ["executor"]]
    assert gz.run_executor(["executor"]) == 1
    assert len(calls) == 3


def test_two_robot_startup_does_not_wait_for_c():
    names = ("tb_lab8_a", "tb_lab8_b")
    for stage, message in (("sim", "Successfully spawned entity [{}]"),
                           ("nav", "[{}.lifecycle_manager_navigation]: Managed nodes are active")):
        text = "\n".join(message.format(ns) for ns in names)
        assert ready(stage, text, names)
        assert not ready(stage, text)


def test_optional_rviz_uses_sim_robots_and_shuts_down_with_run(monkeypatch, tmp_path):
    import sys
    from unittest.mock import MagicMock
    from types import SimpleNamespace
    from marl_swap import gazebo_run as gz

    calls, stopped = [], []
    process = object()
    monkeypatch.setattr(sys, "argv", ["demo", "--domain", "87", "--scenario",
                        str(gz.Path(__file__).parents[1] / "data/scenario_swap2.json"),
                        "--out-dir", str(tmp_path/"demo"), "--gui", "--rviz"])
    monkeypatch.setattr(gz, "check_domain", lambda: None)
    monkeypatch.setattr(gz.socket, "socket", MagicMock)
    monkeypatch.setattr(gz.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(gz.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd) or process)
    def stage_start(stack, out, stage, cfg, names):
        calls.append([*cfg, stage])
        stack.callback(stopped.append, stage)
    monkeypatch.setattr(gz, "start", stage_start)
    monkeypatch.setattr(gz, "stop", stopped.append)
    monkeypatch.setattr(gz.os, "environ", {})
    assert gz.main() == 0
    assert [c[-1] for c in calls] == ["sim", "localise", "nav", "rviz"]
    assert calls[0][:-1] == calls[-1][:-1]
    assert stopped == ["nav", "localise", "sim", process]


def test_retry_aborted_bringup_before_timeout(monkeypatch, tmp_path):
    from contextlib import ExitStack
    from types import SimpleNamespace
    from marl_swap import gazebo_run as gz

    logs = iter(["Failed to bring up all requested nodes. Aborting bringup.",
                 "[tb_lab8_a.lifecycle_manager_navigation]: Managed nodes are active"])

    def launch(*args, stdout, **kwargs):
        stdout.write(next(logs))
        return SimpleNamespace(poll=lambda: None)

    def fail_on_wait(seconds):
        raise AssertionError("Don't wait 75 seconds after a terminal bringup error")

    monkeypatch.setattr(gz.subprocess, "Popen", launch)
    monkeypatch.setattr(gz, "stop", lambda process: None)
    monkeypatch.setattr(gz.time, "sleep", fail_on_wait)
    with ExitStack() as stack:
        gz.start(stack, tmp_path, "nav", [], ["tb_lab8_a"])
    assert (tmp_path / "nav-2.log").exists()
