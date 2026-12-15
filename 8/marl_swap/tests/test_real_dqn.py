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
    assert options(BASE + ["--execute-dqn", "--robots", "tb_a", "tb_b", "tb_c"]).execute_dqn
    for other in (["--dry-run"], ["--localhost-only"], ["--method", "rule"],
                  ["--map", "unknown"], ["--robots", "tb_a"], ["--robots", "tb_a", "tb_b", "tb_c", "tb_d"]):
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


def sample(sigma_y_cm, sigma_yaw_deg=0.):
    import math
    return (0., (), 0., (0., (sigma_y_cm / 100)**2, math.radians(sigma_yaw_deg)**2))


def test_running_check_tolerates_brief_rise_but_not_sustained_or_large():
    from marl_swap.manual_swap import running_problem
    # The estop in real_20261214_141019: one sample at 5.33 cm while moving.
    assert not running_problem([sample(4.9), sample(4.9), sample(5.33)])
    assert not running_problem([sample(9.), sample(9.), sample(7.)])
    assert "y=9.00 cm" in running_problem([sample(9.), sample(9.), sample(9.)])
    assert "in last 3 AMCL samples" in running_problem([sample(9.)] * 3)
    assert not running_problem([sample(9.)] * 2)
    assert "y=12.50 cm" in running_problem([sample(4.), sample(4.), sample(12.5)])
    assert "yaw" in running_problem([sample(4.), sample(4.), sample(4., 26.)])
    assert running_problem([])


def test_validate_uses_running_limits_and_fresh_feedback():
    from collections import deque
    io = HardwareIO.__new__(HardwareIO)
    io.now = lambda: 10.
    io.robots = {"B": "tb_116"}
    io.node = SimpleNamespace(count_publishers=lambda t: 0 if t == "/clock" else 1,
                              get_subscriptions_info_by_topic=lambda t: [SimpleNamespace(node_name=n) for n in listeners])
    listeners = ["rosbag2_recorder", "turtlebot3_node"]
    history = deque([(9.9, (), 0., sample(5.33)[3])] * 3, maxlen=3)
    io.poses = SimpleNamespace(map_ok=True, history={"B": history}, scan_stamp={"B": 9.95})
    io.validate(True)
    listeners.remove("turtlebot3_node")  # the bag recorder alone cannot drive the robot
    with pytest.raises(RuntimeError, match="velocity subscriber missing"):
        io.validate(True)
    listeners.append("turtlebot3_node")
    history.extend([(9.9, (), 0., sample(8.5)[3])] * 3)
    with pytest.raises(RuntimeError, match="tb_116: high AMCL uncertainty"):
        io.validate(True)
    history.extend([(9.9, (), 0., sample(1.)[3])] * 3)
    io.poses.scan_stamp["B"] = 9.
    with pytest.raises(RuntimeError, match="stale scan"):
        io.validate(True)


def test_hardware_localise_uses_real_amcl_overrides():
    import yaml
    from marl_swap.real_run import AMCL_REAL, launch_args
    args = options(BASE)
    assert f"amcl_params_file:={AMCL_REAL}" in launch_args(args, "localise")
    assert not any("amcl_params_file" in a for a in launch_args(args, "rviz"))
    params = yaml.safe_load(AMCL_REAL.read_text())["/**"]["ros__parameters"]
    assert params["sigma_hit"] == 0.08 and params["z_hit"] + params["z_rand"] == pytest.approx(1.)
