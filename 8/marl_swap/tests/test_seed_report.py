"""Invariants for the paired DQN evaluation and the immediate-progress restriction."""
import pytest

from marl_swap import benchmark as bm
from marl_swap.dqn_vdn import DqnPolicy
from marl_swap.grid_builder import ArenaGrid, DEFAULT_OUT
from marl_swap.seed_report import paired, period, replay, validate_run


def test_period_needs_three_exact_repeats_at_the_end():
    assert period([9, 1, 2, 1, 2, 1, 2]) == 2
    assert period([1, 2, 1, 2, 1]) is None
    assert period([3, 3, 3]) == 1
    assert period([3, 3, 3, 4]) is None


def test_paired_costs_use_same_cases_and_keep_both_directions():
    rows = [dict(full=a, reduced=b, full_cost=x, reduced_cost=y)
            for a,b,x,y in [(1,1,20,18),(1,0,90,None),(0,1,None,30),(0,0,None,None)]]
    assert paired(rows, 'full', 'reduced') == dict(both=1, only_first=1, only_second=1,
                                                 neither=1, first_cost=20, second_cost=18)


def test_incomplete_model_is_not_used_for_test_set(tmp_path):
    with pytest.raises(ValueError, match='incomplete'):
        validate_run(tmp_path, 1)


def test_ablation_and_cycle_reproduce_frozen_cases():
    grid = ArenaGrid.load(DEFAULT_OUT)
    policy = DqnPolicy.load(bm.DATA_DIR / 'dqn_vdn_seed0.npz')
    tasks = bm.load_subset(bm.subset_path('S1'))
    assert replay(grid, tasks[38], False, policy, False)['ticks'] == 13
    assert replay(grid, tasks[38], False, policy, True)['failure'] == 'timeout'
    result = replay(grid, tasks[62], False, policy, False)
    assert result['failure'] == 'timeout' and result['period'] == 2


def test_trace_includes_initial_state_and_arrival():
    grid = ArenaGrid.load(DEFAULT_OUT)
    policy = DqnPolicy.load(bm.DATA_DIR / 'dqn_vdn_seed0.npz')
    task = bm.load_subset(bm.subset_path('S1'))[38]
    trace = []
    replay(grid, task, False, policy, False, trace=trace)
    assert len(trace) == 14
    assert trace[3] - trace[2] == 3
    assert trace[-1] == 0


def test_aggregate_weights_each_training_seed_once():
    from marl_swap.seed_report import aggregate
    results = {s: {'all': dict(n=100, full=f, restricted=r)}
               for s, f, r in [(0, 80, 70), (1, 90, 75), (2, 100, 80)]}
    result = aggregate(results)['all']
    assert result['full_pct'] == dict(mean=90, sample_sd=10)
    assert result['gain_pp'] == dict(mean=15, sample_sd=5)


def test_original_uses_archived_weights_and_validation_log():
    meta, logs = validate_run(None, 0)
    assert meta["best"]["tick"] == 980000
    assert len(logs) == 50
    with pytest.raises(ValueError, match="mismatched"):
        validate_run(None, 1)
