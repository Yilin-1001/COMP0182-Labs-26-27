"""PLAN step 5: SPEC §7.3 statistics and the evaluation summary."""

import pytest

from marl_swap import evaluate as ev
from marl_swap.env_2d import scenario_from_cells
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid


def test_wilson_interval_matches_the_textbook_value():
    assert ev.wilson(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert ev.wilson(0, 10)[0] == 0.0 and ev.wilson(10, 10)[1] == 1.0
    assert ev.wilson(0, 0) is None


def test_mcnemar_counts_only_discordant_pairs():
    a = [True] * 10 + [False] * 5 + [True] * 2
    b = [True] * 10 + [True] * 0 + [False] * 5 + [False] * 2
    result = ev.mcnemar_exact(a, b)
    assert (result["only_first"], result["only_second"]) == (2, 0)
    assert result["p"] == pytest.approx(0.5)
    assert ev.mcnemar_exact([True, False], [True, False])["p"] == 1.0


def test_paired_difference_and_bootstrap_interval():
    a, b = [10, 12, 14, 16, 18, 20, 22], [9, 10, 11, 12, 13, 14, 15]
    result = ev.paired(a, b)
    assert result["n"] == 7 and result["mean_diff"] == pytest.approx(4.0)
    assert result["ci95"][0] <= 4.0 <= result["ci95"][1]
    assert result["wilcoxon_p"] < 0.05
    assert ev.paired([], []) == {"n": 0}


def test_episodes_and_summary_on_one_scenario():
    grid = ArenaGrid.load(DEFAULT_OUT)
    scenario = scenario_from_cells("X-0", {"A": (15, 10), "B": (8, 14), "C": (17, 13)},
                                   {"A": (8, 14), "B": (17, 13), "C": (15, 10)})
    records = ev._episodes((grid, scenario, ["cbs_adg", "rule"], None, None, None))
    assert [(r["method"], r["variant"]) for r in records] == [
        ("cbs_adg", "no_delay"), ("cbs_adg", "delay"), ("rule", "no_delay"), ("rule", "delay")]
    summary = ev.summarise(records)
    cbs = summary["groups"]["test/no_delay/cbs_adg"]
    assert cbs["success"] == 1 and cbs["nominal_valid_rate"] == 1.0 and cbs["makespan_exec_mean"] == 11
    assert "test/no_delay/cbs_adg_vs_rule" in summary["comparisons"]


def test_dqn_episodes_load_the_model(tmp_path):
    import numpy as np
    from marl_swap.dqn_vdn import NumpyQ
    grid = ArenaGrid.load(DEFAULT_OUT)
    scenario = scenario_from_cells("X-1", {"A": (15, 10), "B": (8, 14), "C": (17, 13)},
                                   {"A": (8, 14), "B": (17, 13), "C": (15, 10)})
    zero = NumpyQ([(np.zeros((88, 128)), np.zeros(128)), (np.zeros((128, 128)), np.zeros(128)),
                   (np.zeros((128, 5)), np.zeros(5))])
    zero.save(tmp_path / "zero.npz")
    records = ev._episodes((grid, scenario, ["dqn"], tmp_path / "out", None, tmp_path / "zero.npz"))
    assert [(r["method"], r["variant"]) for r in records] == [("dqn", "no_delay"), ("dqn", "delay")]
    assert all(r["violations"] == 0 and r["shield_interventions"] is not None for r in records)
    assert (tmp_path / "out" / "dqn" / "delay" / "X-1.json").exists()
    with pytest.raises(ValueError):
        ev.run(grid, [scenario], ["dqn"], 1, None)
