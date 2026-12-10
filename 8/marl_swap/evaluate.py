"""Run methods on the frozen 2D sets and summarise them with SPEC §7.2 / §7.3 statistics
(PLAN step 5).

    python3 -m marl_swap.evaluate --run baseline_2d --methods cbs_adg rule [--sets test] [--workers 20]
    python3 -m marl_swap.evaluate --run dqn_2d --methods dqn --model marl_swap/data/dqn_vdn_seed0.npz

Each episode's log goes to results/challenge2/<run>/<method>/<variant>/<id>.json; the summary
to results/challenge2/<run>/summary.json (and --summary-copy, if given).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from scipy import stats

from marl_swap import benchmark as bm
from marl_swap.baselines import CbsPlanner, RulePolicy
from marl_swap.dqn_vdn import DqnPolicy
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid
from marl_swap.model import Scenario
from marl_swap.runner import _git_commit, run_cbs_adg, run_online

RESULTS = Path(__file__).resolve().parents[1] / "results" / "challenge2"
VARIANTS = ("no_delay", "delay")
FAILURES = ("timeout", "no_progress", "cbs_exhausted", "cbs_infeasible", "safety_violation",
            "estop", "adg_cycle")
BOOTSTRAP = 10_000


# ------------------------------------------------------------------ statistics
def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Exact McNemar test on paired successes: a binomial test on the discordant pairs."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = 1.0 if n == 0 else stats.binomtest(only_a, n, 0.5).pvalue
    return {"only_first": only_a, "only_second": only_b, "p": round(float(p), 6)}


def paired(a: list[float], b: list[float], seed: int = 0) -> dict:
    """Paired comparison on samples both methods solved: Wilcoxon signed-rank p and a 95 %
    bootstrap interval of the mean difference (first - second)."""
    n = len(a)
    if n == 0:
        return {"n": 0}
    diff = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diff, k=n)) for _ in range(BOOTSTRAP))
    p = 1.0 if all(d == 0 for d in diff) else float(stats.wilcoxon(a, b).pvalue)
    return {"n": n, "mean_first": round(statistics.fmean(a), 3), "mean_second": round(statistics.fmean(b), 3),
            "mean_diff": round(statistics.fmean(diff), 3),
            "ci95": [round(means[int(0.025 * BOOTSTRAP)], 3), round(means[int(0.975 * BOOTSTRAP) - 1], 3)],
            "wilcoxon_p": round(p, 6)}


def _mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 3) if values else None


# ------------------------------------------------------------------ episodes
KEEP = ("success", "failure", "ticks", "makespan_exec", "soc_exec", "makespan_nominal", "soc_nominal",
        "nominal_valid", "min_sep_m", "violations", "blocks", "delays_fired", "planning_ms",
        "decision_ms_mean", "decision_ms_p99", "shield_interventions", "adg_mismatch")


def _episodes(args) -> list[dict]:
    """Every method and variant of one scenario; CBS plans once for both variants."""
    grid, scenario, methods, out_dir, commit, model = args
    records = []
    for method in methods:
        planner, paths = (CbsPlanner(), None) if method == "cbs_adg" else (None, None)
        if planner is not None:
            paths = planner.plan(grid, scenario.starts, scenario.goals)
        for variant in VARIANTS:
            use_delays = variant == "delay"
            if method == "cbs_adg":
                log = run_cbs_adg(grid, scenario, use_delays, planner, paths)
            else:
                policy = DqnPolicy.load(model) if method == "dqn" else RulePolicy()
                log = run_online(grid, scenario, policy, method, use_delays)
            log.meta.update(variant=variant, subset=scenario.subset, git_commit=commit)
            if method == "dqn":
                log.meta["model"] = str(model)
            if out_dir is not None:
                log.write(out_dir / method / variant / f"{scenario.id}.json")
            records.append({"id": scenario.id, "subset": scenario.subset, "method": method,
                            "variant": variant, **{k: log.metrics.get(k) for k in KEEP}})
    return records


def run(grid: ArenaGrid, scenarios: list[Scenario], methods: list[str], workers: int,
        out_dir: Path | None, model: Path | None = None) -> list[dict]:
    if "dqn" in methods and model is None:
        raise ValueError("method dqn needs a model (.npz from marl_swap.train_dqn)")
    commit = _git_commit()
    tasks = [(grid, s, methods, out_dir, commit, model) for s in scenarios]
    with Pool(workers) as pool:
        return [r for batch in pool.imap(_episodes, tasks) for r in batch]


# ------------------------------------------------------------------ summary
def _group(records: list[dict]) -> dict:
    n = len(records)
    ok = [r for r in records if r["success"]]
    failures = Counter(r["failure"] for r in records if r["failure"])
    out = {
        "n": n, "success": len(ok), "success_rate": round(len(ok) / n, 4) if n else None,
        "wilson95": wilson(len(ok), n),
        "failures": {k: failures.get(k, 0) for k in FAILURES} | {k: v for k, v in failures.items() if k not in FAILURES},
        "makespan_exec_mean": _mean(r["makespan_exec"] for r in ok),
        "soc_exec_mean": _mean(r["soc_exec"] for r in ok),
        "min_sep_m": min((r["min_sep_m"] for r in records if r["min_sep_m"] is not None), default=None),
        "violations": sum(r["violations"] or 0 for r in records),
    }
    if records and records[0]["method"] == "cbs_adg":
        planned = [r for r in records if r["nominal_valid"] is not None]
        ms = sorted(r["planning_ms"] for r in records if r["planning_ms"] is not None)
        out.update(
            nominal_valid_rate=round(sum(r["nominal_valid"] for r in planned) / len(planned), 4) if planned else None,
            makespan_nominal_mean=_mean(r["makespan_nominal"] for r in ok),
            soc_nominal_mean=_mean(r["soc_nominal"] for r in ok),
            planning_ms_mean=_mean(ms), planning_ms_p99=round(ms[int(0.99 * (len(ms) - 1))], 2) if ms else None,
            adg_mismatch=sum(r["adg_mismatch"] or 0 for r in records))
    else:
        out.update(decision_ms_mean=_mean(r["decision_ms_mean"] for r in records),
                   decision_ms_p99=max((r["decision_ms_p99"] for r in records if r["decision_ms_p99"] is not None),
                                       default=None),
                   shield_interventions_mean=_mean(r["shield_interventions"] for r in records))
    return out


def summarise(records: list[dict]) -> dict:
    by = defaultdict(list)
    for r in records:
        by[(r["subset"], r["variant"], r["method"])].append(r)
    groups = {f"{s}/{v}/{m}": _group(rs) for (s, v, m), rs in sorted(by.items())}
    comparisons = {}
    cells = sorted({(s, v) for s, v, _ in by})
    methods = sorted({m for _, _, m in by})
    for (s, v), (m1, m2) in itertools.product(cells, itertools.combinations(methods, 2)):
        a = {r["id"]: r for r in by[(s, v, m1)]}
        b = {r["id"]: r for r in by[(s, v, m2)]}
        ids = sorted(set(a) & set(b))
        both = [i for i in ids if a[i]["success"] and b[i]["success"]]
        comparisons[f"{s}/{v}/{m1}_vs_{m2}"] = {
            "success_mcnemar": mcnemar_exact([a[i]["success"] for i in ids], [b[i]["success"] for i in ids]),
            "makespan_exec": paired([a[i]["makespan_exec"] for i in both], [b[i]["makespan_exec"] for i in both]),
            "soc_exec": paired([a[i]["soc_exec"] for i in both], [b[i]["soc_exec"] for i in both]),
        }
    return {"groups": groups, "comparisons": comparisons}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate methods on the frozen 2D sets")
    parser.add_argument("--run", required=True)
    parser.add_argument("--methods", nargs="+", choices=("cbs_adg", "rule", "dqn"), default=["cbs_adg", "rule"])
    parser.add_argument("--model", type=Path, help="DQN weights (.npz) for --methods dqn")
    parser.add_argument("--sets", choices=("test", "val"), default="test")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--grid", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summary-copy", type=Path)
    args = parser.parse_args(argv)
    grid = ArenaGrid.load(args.grid)
    subsets = bm.SUBSETS if args.sets == "test" else tuple(f"VAL-{s}" for s in bm.SUBSETS)
    scenarios = [s for subset in subsets for s in bm.load_subset(bm.subset_path(subset))]
    out_dir = RESULTS / args.run
    records = run(grid, scenarios, args.methods, args.workers, out_dir, args.model)
    summary = {"run": args.run, "git_commit": _git_commit(), "map_sha256": grid.meta.map_sha256,
               "sets": args.sets, "methods": args.methods,
               "model": str(args.model) if args.model else None, **summarise(records)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "records.json").write_text(json.dumps(records, indent=1) + "\n")
    text = json.dumps(summary, indent=1) + "\n"
    (out_dir / "summary.json").write_text(text)
    if args.summary_copy:
        args.summary_copy.parent.mkdir(parents=True, exist_ok=True)
        args.summary_copy.write_text(text)
    for key, group in summary["groups"].items():
        print(f"{key:28s} success {group['success']}/{group['n']} {group['wilson95']} "
              f"makespan {group['makespan_exec_mean']} soc {group['soc_exec_mean']} "
              f"failures { {k: v for k, v in group['failures'].items() if v} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
