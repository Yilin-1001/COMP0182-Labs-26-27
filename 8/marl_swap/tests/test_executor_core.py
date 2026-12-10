"""Step 2: the shared asynchronous executor (SPEC §4.2)."""

import pytest

from marl_swap.eventlog import EventLog
from marl_swap.executor_core import ExecutorCore, classify_pair
from marl_swap.model import Move, Status
from marl_swap.tests.support import open_grid, states_at

GRID = open_grid(12, 12)
Y = GRID.center((0, 5))[1]


def _core(cells):
    log = EventLog()
    return ExecutorCore(GRID, states_at(GRID, cells), log), log


def test_follower_is_deferred_behind_its_leader():
    """A (3,5)->(4,5) and B (0,5)->(1,5): synchronously 0.45 m apart, but B's end is
    0.30 m from A's start, so A goes first and B waits."""
    lead, follow = Move((3, 5), (4, 5)), Move((0, 5), (1, 5))
    assert classify_pair(lead, follow) == "first_then_second"
    core, log = _core({"A": (3, 5), "B": (0, 5)})
    result = core.submit({"A": lead, "B": follow})
    assert result.accepted and result.start_now == ["A"] and result.deferred == {"B": ["A"]}
    assert core.robots["B"].status is Status.DEFERRED
    assert [e["type"] for e in log.events] == ["submit", "start", "submit", "defer"]


@pytest.mark.parametrize("gap, released", [(0.30, False), (0.33, False), (0.3399, False),
                                           (0.34, True), (0.35, True)])
def test_release_needs_the_predicted_gap_to_reach_min_sep(gap, released):
    """B's whole edge ends at x = 0.225; A's remaining sweep starts at its pose."""
    core, _ = _core({"A": (3, 5), "B": (0, 5)})
    core.submit({"A": Move((3, 5), (4, 5)), "B": Move((0, 5), (1, 5))})
    core.update_pose("A", (0.225 + gap, Y), 1.0)
    assert (core.releasable() == ["B"]) is released
    if released:
        assert core.start("B") == Move((0, 5), (1, 5))
        assert core.robots["B"].status is Status.IN_TRANSIT
    else:
        with pytest.raises(RuntimeError):
            core.start("B")


@pytest.mark.parametrize("gap, released", [(0.35, False), (0.3799, False), (0.38, True)])
def test_localisation_margin_raises_the_measured_release_gap(gap, released):
    """The ROS executor's margin (SPEC §4.2 item 4) applies to measured gaps only."""
    core = ExecutorCore(GRID, states_at(GRID, {"A": (3, 5), "B": (0, 5)}), EventLog(), margin_m=0.04)
    core.submit({"A": Move((3, 5), (4, 5)), "B": Move((0, 5), (1, 5))})
    core.update_pose("A", (0.225 + gap, Y), 1.0)
    assert (core.releasable() == ["B"]) is released


def test_progress_is_the_clipped_projection():
    core, _ = _core({"A": (3, 5), "B": (8, 8)})
    core.submit({"A": Move((3, 5), (4, 5))})
    for x, progress in ((0.5, 0.0), (0.6, 0.5), (0.7, 1.0)):
        core.update_pose("A", (x, Y + 0.02), 1.0)
        assert core.robots["A"].progress == pytest.approx(progress)


def test_batch_is_rejected_whole_and_logged():
    core, log = _core({"A": (0, 5), "B": (3, 5), "C": (8, 8)})
    core.submit({"B": Move((3, 5), (4, 5))})
    result = core.submit({"A": Move((0, 5), (1, 5)), "C": Move((8, 8), (8, 9))})
    assert not result.accepted and "in_transit" in result.reason
    assert core.robots["C"].status is Status.IDLE        # nothing in the batch started
    assert log.of_type("block")


def test_cannot_resubmit_a_moving_robot_or_a_wrong_source():
    core, _ = _core({"A": (0, 5), "B": (8, 8)})
    assert not core.submit({"A": Move((1, 5), (2, 5))}).accepted
    core.submit({"A": Move((0, 5), (1, 5))})
    assert not core.submit({"A": Move((0, 5), (0, 6))}).accepted


def test_arrival_and_parking():
    core, log = _core({"A": (0, 5), "B": (8, 8)})
    core.submit({"A": Move((0, 5), (1, 5))})
    core.mark_arrived("A", parked=True)
    state = core.robots["A"]
    assert state.cell == (1, 5) and state.status is Status.PARKED and state.committed is None
    assert log.of_type("arrive")[0]["data"]["cell"] == [1, 5]
    with pytest.raises(RuntimeError):
        core.mark_arrived("A")


def test_waits_in_a_batch_are_ignored_and_parked_robots_are_obstacles():
    core, _ = _core({"A": (0, 5), "B": (3, 5)})
    core.submit({"B": Move((3, 5), (4, 5))})
    core.mark_arrived("B", parked=True)
    assert core.submit({"A": Move((0, 5), (0, 5))}).accepted
    assert core.robots["A"].status is Status.IDLE
    assert core.submit({"A": Move((0, 5), (1, 5))}).accepted          # 0.45 m from B
    core.mark_arrived("A")
    assert not core.submit({"A": Move((1, 5), (2, 5))}).accepted      # would be 0.30 m


def test_snapshot_is_a_copy_and_separations_are_listed():
    core, _ = _core({"A": (0, 5), "B": (4, 5), "C": (0, 9)})
    snap = core.snapshot()
    snap["A"].cell = (9, 9)
    assert core.robots["A"].cell == (0, 5)
    distances = {p.robots: p.distance_m for p in core.separation_status()}
    assert distances[("A", "B")] == pytest.approx(0.6)
    assert distances[("A", "C")] == pytest.approx(0.6)
