"""Summarise a finished search sweep. Run from 8/ with python3 -m marl_swap.cbs_budget_report."""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter

from marl_swap import cbs_budget as sweep
from marl_swap.baselines import CbsPlanner
from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid
from marl_swap.runner import run_cbs_adg

DOCS = sweep.ROOT / "docs"
VARIANTS = ("no_delay", "delay")
SECONDS = (1, 5, 10, 30, 60, 120, 180, 300, 600)


def replay(grid, scenario, result):
    paths = {n: [tuple(c) for c in p] for n, p in result["paths"].items()}
    if not sweep.bm._valid_plan(grid, scenario, paths):
        raise ValueError(f"Invalid plan for {scenario.id}")
    planner = CbsPlanner(sweep.BUDGET)
    planner.last_planning_ms = result.get("planning_ms")
    metrics = {}
    for variant in VARIANTS:
        log = run_cbs_adg(grid, scenario, variant == "delay", planner, paths)
        if "episodes" in result and log.metrics != result["episodes"][variant]["metrics"]:
            raise ValueError(f"Replay mismatch for {scenario.id} {variant}")
        metrics[variant] = log.metrics
    return metrics


def load():
    grid = ArenaGrid.load(DEFAULT_OUT)
    tasks = []
    for s in sweep.frozen(grid):
        if s.witness["source"] == "cbs-10k":
            tasks.append(dict(id=s.id, status="reused", metrics=replay(grid, s, s.witness)))
            continue
        path = sweep.OUT / "tasks" / f"{s.id}.json"
        if not path.exists():
            raise RuntimeError(f"Missing {s.id}. Finish the search before reporting.")
        r = json.loads(path.read_text())
        marks = r["checkpoints"]
        n = marks[-1]["expansions"]
        if (r["id"] != s.id or r["fingerprint"] != sweep.fingerprint(grid, s)
                or r["budget"] != sweep.BUDGET or r["time_limit_s"] is not None
                or r["status"] not in {"exhausted", "solved", "infeasible"}
                or not 10000 < n <= sweep.BUDGET
                or (r["status"] == "exhausted" and n != sweep.BUDGET)
                or [m["expansions"] for m in marks] != [k for k in sweep.CHECKPOINTS if k < n] + [n]):
            raise ValueError(f"Invalid budget or inputs for {s.id}")
        r["metrics"] = replay(grid, s, r) if r["status"] == "solved" else {}
        tasks.append(r)
    return tasks


def solved_at(task, budget):
    return task["status"] == "reused" or (
        task["status"] == "solved" and task["checkpoints"][-1]["expansions"] <= budget)


def cost_at(task, budget):
    """Stop at the requested cap or the actual end of search, whichever came first."""
    marks = task["checkpoints"]
    return next((m for m in marks if m["expansions"] >= budget), marks[-1])


def outcomes(tasks, budget):
    planned = [r for r in tasks if solved_at(r, budget)]
    out = dict(tasks=len(tasks), planned=len(planned))
    for v in VARIANTS:
        metrics = [r["metrics"][v] for r in planned]
        good = [m for m in metrics if m["success"]]
        out[v] = dict(success=len(good), violations=sum(m.get("violations", 0) for m in metrics),
                      adg_mismatch=sum(m.get("adg_mismatch", 0) for m in metrics),
                      failures=dict(Counter(m["failure"] for m in metrics if not m["success"])),
                      delayed=sum(bool(m.get("delays_fired")) for m in metrics),
                      min_sep_m=min((m["min_sep_m"] for m in metrics if "min_sep_m" in m), default=None),
                      **{k: round(statistics.fmean(m[k] for m in good), 3) if good else None
                         for k in ("makespan_exec", "soc_exec")})
    return out


def summary(tasks):
    hard = [r for r in tasks if r["status"] != "reused"]
    solved = [r for r in hard if r["status"] == "solved"]
    by_budget = {}
    for cap in sweep.CHECKPOINTS:
        costs = [cost_at(r, cap) for r in hard]
        by_budget[cap] = dict(**outcomes(tasks, cap),
                              by_subset={s: outcomes([r for r in tasks if r["id"].startswith(s)], cap)
                                         for s in sweep.bm.SUBSETS},
                              retry_mean_s=round(statistics.fmean(m["seconds"] for m in costs), 3),
                              retry_median_s=round(statistics.median(m["seconds"] for m in costs), 3),
                              retry_peak_mib=max(m["peak_mib"] for m in costs))
    return dict(budget=sweep.BUDGET, time_limit_s=None, counts=dict(Counter(t["status"] for t in tasks)),
                retry_commits=sorted({r["git_commit"] for r in hard}),
                retry_max_s=round(max(r["planning_ms"] for r in hard) / 1000, 3),
                retry_solved_by_second={s: sum(r["planning_ms"] <= s*1000 for r in solved)
                                        for s in SECONDS},
                by_budget=by_budget)


def write_csv(tasks, path):
    rows = []
    for r in tasks:
        if r["status"] == "reused":
            continue
        marks = r["checkpoints"]
        row = dict(id=r["id"], status=r["status"], expansions=marks[-1]["expansions"],
                   planning_s=round(r["planning_ms"]/1000, 6), peak_mib=marks[-1]["peak_mib"])
        for cap in sweep.CHECKPOINTS:
            m = cost_at(r, cap)
            row[f"s_at_{cap}"] = m["seconds"] if m["expansions"] == cap else None
            row[f"mib_at_{cap}"] = m["peak_mib"] if m["expansions"] == cap else None
        for v in VARIANTS:
            for k in ("success", "failure", "delays_fired", "min_sep_m", "makespan_exec", "soc_exec"):
                row[f"{v}_{k}"] = r["metrics"].get(v, {}).get(k)
        rows.append(row)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(data, tasks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from marl_swap.report_figures import COLOUR, _style

    blue, green = COLOUR["cbs_adg"], "#087f69"
    caps = list(data["by_budget"])
    vals = list(data["by_budget"].values())
    hard = [r for r in tasks if r["status"] != "reused"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    a, b, c, d = axes.flat
    for ax in axes.flat:
        _style(ax)
        ax.tick_params(labelsize=9)
    labels = [f"{k//1000}k" for k in caps]
    rate = [100*v["planned"]/v["tasks"] for v in vals]
    a.plot(labels, rate, "o-", color=blue)
    for i, (pct, v) in enumerate(zip(rate, vals)):
        a.annotate(f"{v['planned']}  ({pct:.1f}%)", (i, pct), xytext=(0, -14 if i == 0 else 15),
                   textcoords="offset points", ha="center", fontsize=8)
    a.margins(x=.13, y=.24)
    a.set_title("Valid plans across 300 tasks", loc="left")
    a.set_ylabel("Solved (%)")
    a.set_xlabel("CBS expansion limit")
    times = sorted(r["planning_ms"]/1000 for r in hard if r["status"] == "solved")
    end = data["retry_max_s"]
    b.step([0, *times, end], [0, *range(1, len(times)+1), len(times)], where="post", color=blue)
    b.set(xlabel="Planning time per task (s)", ylabel="Additional plans found", ylim=(0, len(times)*1.15+1))
    b.set_title(f"Time to solve among {len(hard)} retries", loc="left")
    c.boxplot([[cost_at(r, k)["peak_mib"] for r in hard] for k in caps],
              widths=.5, patch_artist=True, boxprops=dict(facecolor="#d5e8ff", edgecolor=blue),
              medianprops=dict(color=blue, linewidth=2), flierprops=dict(markersize=3))
    c.set_xticks(range(1, len(caps)+1), labels)
    c.set(xlabel="CBS expansion limit", ylabel="Peak process RSS (MiB)")
    c.set_title("Memory per retry, including early exits", loc="left")
    ref = json.loads((DOCS / "three_way_2d_summary.json").read_text())["groups"]
    names = ["Rule", "CBS 10k", "CBS 200k", "DQN + VDN"]
    for offset, variant, legend, color in [(-.18, "no_delay", "No delay", blue), (.18, "delay", "Delay enabled", green)]:
        def total(method):
            return sum(ref[f"{s}/{variant}/{method}"]["success"] for s in sweep.bm.SUBSETS)
        counts = [total("rule"), total("cbs_adg"), vals[-1][variant]["success"], total("dqn")]
        bars = d.bar([i+offset for i in range(4)], [n/3 for n in counts], width=.34, label=legend, color=color)
        d.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    d.set_xticks(range(4), names)
    d.set(ylabel="Safe success (%)", ylim=(0, 119))
    d.set_title("2D execution, 300 tasks per variant", loc="left")
    d.legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("Three-robot swapping   /   CBS search budget", x=.075, ha="left", fontsize=16, weight="bold")
    fig.tight_layout(pad=1.6)
    dest = sweep.ROOT / "figures/challenge2/cbs_200k.png"
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest, dpi=165)
    plt.close(fig)


def main():
    tasks = load()
    data = summary(tasks)
    for cap, stats in data["by_budget"].items():
        print(cap, "plans", stats["planned"], "safe", *(stats[v]["success"] for v in VARIANTS))
    sweep.save(DOCS / "cbs_200k_summary.json", data)
    write_csv(tasks, DOCS / "cbs_200k_tasks.csv")
    plot(data, tasks)


if __name__ == "__main__":
    main()
