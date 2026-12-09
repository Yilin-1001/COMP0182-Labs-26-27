import json

import pytest

from marl_swap.eventlog import EventLog
from marl_swap.model import Action, DelayEvent, Move, RobotState, Scenario, Status


def test_action_order_and_apply():
    assert [a.name for a in Action] == ["N", "S", "E", "W", "WAIT"]
    assert Action.E.apply((3, 4)) == (4, 4)
    assert Action.between((3, 4), (3, 3)) is Action.S


def test_move_rejects_jumps():
    assert Move((1, 1), (1, 1)).is_wait
    with pytest.raises(ValueError):
        Move((1, 1), (2, 2))


def test_robot_state_round_trip():
    state = RobotState("B", (5, 6), (10, 11), Status.IN_TRANSIT, Move((5, 6), (5, 7)),
                       0.4, (0.82, 0.97), 12.5, 2)
    again = RobotState.from_dict(json.loads(json.dumps(state.to_dict())))
    assert again == state


def test_scenario_round_trip():
    scenario = Scenario("S2-0001", "S2", 182, {"A": (1, 2), "B": (5, 6), "C": (9, 9)},
                        {"A": (5, 6), "B": (9, 9), "C": (1, 2)}, {"A": 0, "B": 90, "C": 270},
                        (DelayEvent("B", 7, 5),), {"source": "cbs-200k", "makespan": 31})
    assert Scenario.from_dict(json.loads(json.dumps(scenario.to_dict()))) == scenario


def test_event_log_round_trip_and_types():
    log = EventLog(meta={"method": "cbs_adg"})
    log.add(3.0, "defer", "B", leader="A")
    assert EventLog.from_dict(json.loads(json.dumps(log.to_dict()))).events == log.events
    with pytest.raises(ValueError):
        log.add(1.0, "teleport", "A")
