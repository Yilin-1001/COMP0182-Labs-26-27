import csv
import math

import pytest

from marl_swap import recording, ros2_executor as rx
from marl_swap.benchmark import DATA_DIR
from marl_swap.env_2d import scenario_from_cells
from marl_swap.kinematic import KinematicWorld
from marl_swap.real_maps import planning_grid
from marl_swap.real_run import options


@pytest.mark.parametrize("count,interrupt", [(2, False), (3, False), (3, True)])
def test_live_rows(tmp_path, count, interrupt):
    robots = dict(list(zip("ABC", ["tb_111", "tb_112", "tb_116"]))[:count])
    args = options(["--domain", "111", "--robots", *robots.values(), "--method", "dqn", "--execute-dqn"])
    assert str(args.out_dir).startswith(f"recordings/swap{count}_")
    grid = planning_grid("custom")
    if count == 2:
        scenario, _ = rx.load_scenario(DATA_DIR / "scenario_swap2.json")
    else:
        starts = dict(A=(6, 18), B=(6, 4), C=(18, 18))
        scenario = scenario_from_cells("test", starts, dict(A=starts["B"], B=starts["C"], C=starts["A"]))
    dispatch, _ = rx.make_dispatch(grid, scenario, "dqn")
    dispatch.strict_barrier = True
    ctrl = rx.Controller(grid, scenario, dispatch, sensor_only=True)
    world = KinematicWorld(grid, scenario)
    with recording.terminal_log(tmp_path):
        report = recording.Waypoints(tmp_path, ctrl, robots)
        try:
            for i in range(10000):
                obs = world.observe()
                world.apply(ctrl.step(i / rx.LOOP_HZ, obs))
                report.observe(ctrl, obs)
                if interrupt and i == 2:
                    ctrl._estop("test interruption")
                if ctrl.done:
                    break
                world.advance(1 / rx.LOOP_HZ)
        finally:
            report.close(ctrl)
    with (tmp_path / "waypoints.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(dispatch.decision_ms) * count
    assert {r["namespace"] for r in rows} == set(robots.values())
    assert "STEP 01" in (tmp_path / "terminal.log").read_text()
    if interrupt:
        assert all(r["status"] == "STOPPED" and not r["actual_x_m"] for r in rows)
        return
    assert ctrl.metrics()["success"]
    moves = [r for r in rows if r["action"] == "MOVE"]
    assert len(moves) == len(ctrl.log.of_type("arrive"))
    assert len(moves) < len(rows)
    for r in moves:
        assert r["status"] == "ARRIVED" and float(r["duration_s"]) > 0
        x, y = float(r["actual_x_m"]), float(r["actual_y_m"])
        target = float(r["target_x_m"]), float(r["target_y_m"])
        assert math.dist((x, y), target) == pytest.approx(float(r["error_m"]), abs=1e-5)


def test_capture_only_current_viewer(tmp_path, monkeypatch):
    log = tmp_path / "rviz.log"
    log.write_text("[INFO] [rviz2-1]: process started with pid [456]")
    tree = '\n'.join(f'{i} "/tmp/lab8.rviz* - RViz": ("rviz2" "rviz2")' for i in ("0x1", "0x2"))
    def query(cmd, **kwargs):
        if cmd[0] == "xwininfo":
            return tree
        return "_NET_WM_PID(CARDINAL) = " + ("456\n" if cmd[2] == "0x2" else "123\n")
    monkeypatch.setattr(recording.subprocess, "check_output", query)
    assert recording.rviz_window(log) == "0x2"


def test_no_display_preserves_terminal_and_stdin(tmp_path, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    stdin = recording.sys.stdin
    with recording.terminal_log(tmp_path), recording.video(tmp_path):
        assert recording.sys.stdin is stdin
        print("READY")
    text = (tmp_path / "terminal.log").read_text()
    assert "Video unavailable" in text and "READY" in text
