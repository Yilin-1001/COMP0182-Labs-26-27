from types import SimpleNamespace
import pytest
from marl_swap.real_run import options
from marl_swap.real_dqn import checked_velocity, HardwareIO
from marl_swap.ros2_executor import Status

BASE = "--domain 116 --robots tb_111 tb_116 --method dqn --map official".split()


def test_execution_opt_in():
    assert not options(BASE).execute_dqn
    assert options(BASE + ["--execute-dqn"]).execute_dqn
    assert options(BASE + ["--execute-dqn", "--map", "custom"]).map == "custom"
    for other in (["--dry-run"], ["--localhost-only"], ["--method", "rule"],
                  ["--map", "unknown"], ["--robots", "tb_a", "tb_b", "tb_c"]):
        with pytest.raises(SystemExit):
            options(BASE + ["--execute-dqn"] + other)


@pytest.mark.parametrize("speed", [(0.061, 0.), (-0.01, 0.), (0., 0.31), (0., float("nan"))])
def test_reject_bad_speed(speed):
    with pytest.raises(RuntimeError):
        checked_velocity(*speed)


def test_gate_only_for_fresh_accepted_move(monkeypatch):
    monkeypatch.setattr("marl_swap.real_dqn.time.monotonic", lambda: 2.)
    io = HardwareIO.__new__(HardwareIO)
    def twist():
        return SimpleNamespace(linear=SimpleNamespace(x=0.), angular=SimpleNamespace(z=0.))
    messages = []
    io.Twist = twist
    io.outputs = {"A": SimpleNamespace(publish=messages.append)}
    io.cm = {"A": {}}
    cmd = twist()
    cmd.linear.x = 0.05
    state = SimpleNamespace(status=Status.IN_TRANSIT)
    controller = SimpleNamespace(core=SimpleNamespace(robots={"A": state}))
    io.handles = {"A": None}
    io.samples = {"A": (1.95, cmd)}
    io.forward(controller)
    io.handles["A"] = object()
    io.forward(controller)
    io.samples["A"] = (1., cmd)
    io.forward(controller)
    state.status = Status.IDLE
    io.samples["A"] = (1.95, cmd)
    io.forward(controller)
    assert [m.linear.x for m in messages] == [0., 0.05, 0., 0.]


@pytest.mark.parametrize("scan,amcl,var,reason", [
    (0.51, 0.2, (0., 0., 0.), "stale scan"),
    (-0.12, 0.2, (0., 0., 0.), "future scan"),
    (0.1, 2.01, (0., 0., 0.), "stale AMCL"),
    (0.1, 0.2, (0.002601, 0., 0.), "x=5.10 cm"),
    (0.1, 0.2, (0., 0., 0.04), "yaw=11.46 deg"),
    (0.1, 0.2, (0., float("nan"), 0.), "invalid y"),
])
def test_feedback_diagnostics(scan, amcl, var, reason):
    from marl_swap.manual_swap import feedback_problem
    assert reason in feedback_problem(scan, amcl, var)
    assert not feedback_problem(0.5, 2.0, (0.05**2, 0., 0.))


def test_reject_uncertain_history_before_go():
    from marl_swap.manual_swap import check_pose_window
    good = (1., (), 0., (0., 0., 0.))
    bad = (0., (), 0., (0., 0.0036, 0.))
    with pytest.raises(ValueError, match="y=6.00 cm"):
        check_pose_window("A", [bad, good, good])
    check_pose_window("A", [good]*3)

