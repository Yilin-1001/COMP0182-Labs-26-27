"""Reproduce P2.4 (add --original) or P2.5 on the frozen S1/S2/S3 test tasks.

OPENBLAS_NUM_THREADS=1 python3 -m marl_swap.seed_report --workers 6
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics as stats
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from marl_swap import benchmark as bm
from marl_swap.baselines import progress_sum
from marl_swap.dqn_vdn import DqnPolicy, observe
from marl_swap.env_2d import Env2D
from marl_swap.grid_builder import ArenaGrid, DEFAULT_OUT, LAB8
from marl_swap.validity import valid_joint_actions

RUNS = LAB8 / "results/challenge2/dqn"
DOCS = LAB8 / "docs"
VARIANTS = ("no_delay", "delay")


def period(sequence):
    """Shortest suffix period spanning at least three copies, including actions."""
    for k in range(1, len(sequence)//3+1):
        if sequence[-k:] == sequence[-2*k:-k] == sequence[-3*k:-2*k]:
            return k
    return None


def replay(grid, task, delay, policy, restrict, trace=None):
    env = Env2D(grid, task, use_delays=delay)
    sequence = []
    sacrifices = 0
    while True:
        states = env.states
        if trace is not None:
            trace.append(sum(grid.dist(s.cell, s.goal) for s in states.values()))
        if env.done:
            break
        valid = valid_joint_actions(grid, states)
        gains = [progress_sum(grid, states, joint) for joint in valid]
        best = max(gains)
        if restrict:
            valid = [joint for joint, gain in zip(valid, gains) if gain == best]
        choice = policy.decide(grid, states, valid)
        sacrifices += int(progress_sum(grid, states, choice) < best)
        sequence.append((observe(grid, states).tobytes(), tuple(choice[n] for n in sorted(choice))))
        env.step(choice)
    m = env.metrics()
    return dict(success=int(m["success"]), ticks=m["ticks"], cost=m["soc_exec"],
                makespan=m["makespan_exec"], failure=m["failure"], violations=m["violations"],
                period=None if m["success"] else period(sequence), non_greedy=sacrifices,
                min_sep_m=m["min_sep_m"], delays_fired=m["delays_fired"])


def paired(rows, first, second):
    common = [r for r in rows if r[first] and r[second]]
    def cost(name):
        return round(stats.mean(r[name+"_cost"] for r in common), 3) if common else None
    return dict(both=len(common), only_first=sum(bool(r[first] and not r[second]) for r in rows),
                only_second=sum(bool(r[second] and not r[first]) for r in rows),
                neither=sum(not (r[first] or r[second]) for r in rows),
                first_cost=cost(first), second_cost=cost(second))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(folder):
    return bm.DATA_DIR / "dqn_vdn_seed0.npz" if folder is None else folder / "best.npz"


def validate_run(folder, seed):
    # The original model and logs are versioned outside the local training directory.
    summary = DOCS / "dqn_seed0_training_summary.json" if folder is None else folder / "summary.json"
    log = DOCS / "dqn_seed0_training_log.jsonl" if folder is None else folder / "log.jsonl"
    if not all(f.is_file() for f in (summary, log, checkpoint(folder))):
        raise ValueError(f"incomplete training run: {folder}")
    meta = json.loads(summary.read_text())
    logs = [json.loads(line) for line in log.read_text().splitlines()]
    cfg = meta["config"]
    if (cfg["seed"] != seed or cfg["ticks"] != meta["ticks"] or meta["ticks"] != 1_000_000
            or meta["validation"] != 150 or [r["tick"] for r in logs] != list(range(20000,1000001,20000))
            or any(r["val"]["n"] != 300 for r in logs)):
        raise ValueError(f"incomplete or mismatched training run: {folder}")
    best = max(logs, key=lambda r: (r["val"]["success"], -(r["val"]["soc_mean"] or float("inf"))))
    with np.load(checkpoint(folder)) as weights:
        if (int(weights["meta_seed"]) != seed or int(weights["meta_tick"]) != best["tick"]
                or meta["best"] != dict(best["val"], tick=best["tick"])):
            raise ValueError(f"checkpoint does not match validation selection: {folder}")
    meta["model_sha256"] = digest(checkpoint(folder))
    return meta, logs


@lru_cache(None)
def model(folder):
    return DqnPolicy.load(checkpoint(folder))


@lru_cache(None)
def arena():
    return ArenaGrid.load(DEFAULT_OUT)


def evaluate(job):
    folder, seed, task, variant = job
    row = dict(seed=seed, task=task.id, variant=variant)
    for name in ("full", "restricted"):
        metrics = replay(arena(), task, variant=="delay", model(folder), name=="restricted")
        row[name] = metrics.pop("success")
        row.update({f"{name}_{k}": v for k, v in metrics.items()})
    return row


def summarise(rows):
    out = dict(n=len(rows))
    for name in ("full", "restricted", "rule", "cbs"):
        out[name] = sum(r[name] for r in rows)
    out.update(failures=dict(Counter(r["full_failure"] for r in rows if not r["full"])),
               periods=dict(Counter(str(r["full_period"]) for r in rows if not r["full"])),
               violations=sum(r["full_violations"] for r in rows),
               min_sep_m=min(r["full_min_sep_m"] for r in rows),
               delay_triggered=sum(r["full_delays_fired"]>0 for r in rows))
    for name in ("restricted", "rule", "cbs"):
        out["vs_"+name] = paired(rows, "full", name)
    out["restricted_vs_rule"] = paired(rows, "restricted", "rule")
    return out


def aggregate(results):
    """Use seeds as replicates. Compute the paired difference before its SD."""
    def describe(values):
        return dict(mean=round(stats.mean(values), 4), sample_sd=round(stats.stdev(values), 4))

    out = {}
    for key in next(iter(results.values())):
        rows = [seed[key] for seed in results.values()]
        full = [100*r["full"]/r["n"] for r in rows]
        restricted = [100*r["restricted"]/r["n"] for r in rows]
        out[key] = dict(full_pct=describe(full), restricted_pct=describe(restricted),
                        gain_pp=describe([f-r for f, r in zip(full, restricted)]))
    return out


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--original", action="store_true")
    cli.add_argument("--runs", type=Path, default=RUNS)
    cli.add_argument("--out", type=Path, default=DOCS)
    args = cli.parse_args()
    folders = {0: None} if args.original else {
        0: args.runs / "dqn_seed0_repeat", 1: args.runs / "dqn_seed1", 2: args.runs / "dqn_seed2"}
    prefix = "p24" if args.original else "p25"
    training, curve = {}, []
    for seed, folder in folders.items():
        meta, logs = validate_run(folder, seed)
        if meta["map_sha256"] != arena().meta.map_sha256:
            raise ValueError("map mismatch")
        training[seed] = meta
        for row in logs:
            curve.append(dict(seed=seed, tick=row["tick"], train_success=row["train_success"],
                              loss=row["loss"], validation_success=row["val"]["success"],
                              validation_soc=row["val"]["soc_mean"], selected=int(row["tick"]==meta["best"]["tick"])))
    if args.original and training[0]["model_sha256"] != (
            "680a9aca0a327e970f8e5f201ec3ce3d903203143f2ff6941bc12458db4402c3"):
        raise ValueError("original model differs from deployed model")
    for seed, meta in training.items():
        if (meta["config"] != dict(training[0]["config"], seed=seed)
                or meta["git_commit"] != training[0]["git_commit"]):
            raise ValueError("training protocol mismatch")
    tasks = [s for k in bm.SUBSETS for s in bm.load_subset(bm.subset_path(k))]
    with (DOCS/"challenge2_comparison.csv").open() as stream:
        ref = {(r["task"], r["variant"]):r for r in csv.DictReader(stream)}
    if len(tasks) != 300 or len(ref) != 600 or len({s.id for s in tasks}) != 300:
        raise ValueError("unexpected test set")
    jobs = [(folder, seed, task, v) for seed, folder in folders.items() for task in tasks for v in VARIANTS]
    with Pool(args.workers) as pool:
        rows = pool.map(evaluate, jobs, chunksize=4)
    for r in rows:
        base = ref[r["task"], r["variant"]]
        for name in ("cbs", "rule"):
            r[name] = int(base[name+"_success"])
            r[name+"_cost"] = int(base[name+"_soc_exec"]) if r[name] else None
            r[name+"_makespan"] = int(base[name+"_makespan_exec"]) if r[name] else None
        if args.original:
            for a,b in (("full","success"),("full_ticks","steps"),("full_failure","failure"),
                        ("full_cost","soc_exec"),("full_makespan","makespan_exec"),("full_violations","violations")):
                if (str(r[a]) if r[a] is not None else "") != base["dqn_"+b]:
                    raise ValueError(f"seed 0 replay mismatch at {r['task']} {r['variant']} {a}")
    results = {}
    for seed in folders:
        sr = [r for r in rows if r["seed"]==seed]
        results[seed] = {"all":summarise(sr)}
        for variant in VARIANTS:
            results[seed][variant] = summarise([r for r in sr if r["variant"]==variant])
        for k in bm.SUBSETS:
            results[seed][k] = summarise([r for r in sr if r["task"].startswith(k+"-")])
        print(seed,results[seed]["all"])
    counts = Counter((r["task"], r["variant"]) for r in rows if r["full"])
    coverage = Counter(counts[key] for key in ref)
    report = dict(training=training, test=results, success_seed_histogram=dict(sorted(coverage.items())),
                  reference_sha256=digest(DOCS / "challenge2_comparison.csv"),
                  validation_sha256={k: digest(bm.subset_path("VAL-"+k)) for k in bm.SUBSETS},
                  test_sha256={k:digest(bm.subset_path(k)) for k in bm.SUBSETS})
    if len(results) > 1:
        report["across_seeds"] = aggregate(results)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/f"{prefix}_episodes.csv", rows)
    write_csv(args.out/f"{prefix}_validation.csv", curve)
    (args.out/f"{prefix}_summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
