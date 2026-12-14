"""Budget accounting tests on a short real CBS search and small artificial records."""
import json

import pytest

from marl_swap import cbs_budget as sweep
from marl_swap import cbs_budget_report as report
from marl_swap.baselines import CbsPlanner, Exhausted
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid


@pytest.fixture
def scenario():
    return sweep.bm.load_subset(sweep.bm.subset_path("S1"))[1]  # S1-0001, eight high-level nodes


def test_measure_matches_original_and_exact_limit(scenario, monkeypatch):
    g = ArenaGrid.load(DEFAULT_OUT)
    original = sweep.cbs.detect_conflict
    monkeypatch.setattr(sweep, "CHECKPOINTS", (1, 2, 3))
    paths, marks = sweep.measure(g, scenario, CbsPlanner(10000), 4096)
    assert isinstance(paths, dict)
    assert paths == CbsPlanner().plan(g, scenario.starts, scenario.goals)
    n = marks[-1]["expansions"]
    assert n > 1 and marks[0]["expansions"] == 1
    assert CbsPlanner(n).plan(g, scenario.starts, scenario.goals) == paths
    assert isinstance(CbsPlanner(n-1).plan(g, scenario.starts, scenario.goals), Exhausted)
    assert sweep.cbs.detect_conflict is original


def test_memory_stop_does_not_write_completed_task(tmp_path, scenario, monkeypatch):
    (tmp_path / "running").mkdir()
    (tmp_path / "tasks").mkdir()
    monkeypatch.setattr(sweep, "available_mib", lambda: 0)
    _, outcome, _ = sweep.run_one((scenario, "test", tmp_path, 4096))
    assert outcome == "memory_guard"
    assert not list((tmp_path / "tasks").iterdir())


def test_plan_replays_and_checkpoints_stop_at_solution(tmp_path, scenario, monkeypatch):
    (tmp_path / "running").mkdir()
    (tmp_path / "tasks").mkdir()
    monkeypatch.setattr(sweep, "CHECKPOINTS", (1, 2, 3))
    sweep.run_one((scenario, "test", tmp_path, 4096))
    r = json.loads((tmp_path / "tasks/S1-0001.json").read_text())
    assert r["time_limit_s"] is None
    metrics = report.replay(ArenaGrid.load(DEFAULT_OUT), scenario, r)
    assert all(m["nominal_valid"] and m["success"] for m in metrics.values())
    n = r["checkpoints"][-1]["expansions"]
    assert report.cost_at(r, 1)["expansions"] == 1
    assert report.cost_at(r, n+1)["expansions"] == n
    assert not report.solved_at(r, n-1)
    assert report.solved_at(r, n)
    assert not report.solved_at(dict(r, status="exhausted"), n)
