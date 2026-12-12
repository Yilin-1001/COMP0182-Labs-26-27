"""Figures for the three-way comparison (PLAN step 7), from the committed summaries.

    python3 -m marl_swap.report_figures [--out figures/challenge2]

Reads docs/three_way_2d_summary.json, docs/dqn_seed0_training_log.jsonl and
docs/gazebo_final_summary.json (if present); writes PNGs. With --gazebo DIR it first
rebuilds docs/gazebo_final_summary.json from the episode logs in DIR.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
METHODS = ("cbs_adg", "rule", "dqn")
LABEL = {"cbs_adg": "CBS + ADG", "rule": "Rule", "dqn": "DQN + VDN"}
COLOUR = {"cbs_adg": "#257de0", "rule": "#f47230", "dqn": "#00b894"}   # fixed categorical order
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
SUBSETS = ("S1", "S2", "S3")
VARIANTS = ("no_delay", "delay")


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def success_rates(summary: dict, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    width = 0.26
    for ax, variant in zip(axes, VARIANTS):
        for k, method in enumerate(METHODS):
            xs, ys, lo, hi = [], [], [], []
            for i, subset in enumerate(SUBSETS):
                g = summary["groups"][f"{subset}/{variant}/{method}"]
                p = g["success_rate"]
                xs.append(i + (k - 1) * (width + 0.02))
                ys.append(100 * p)
                lo.append(100 * (p - g["wilson95"][0]))
                hi.append(100 * (g["wilson95"][1] - p))
            ax.bar(xs, ys, width, color=COLOUR[method], label=LABEL[method], edgecolor="white", linewidth=2)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK_2, elinewidth=1, capsize=3)
            for x, y in zip(xs, ys):
                ax.text(x, 2, f"{y:.0f}", ha="center", va="bottom", fontsize=8, color="white", fontweight="bold")
        ax.set_xticks(range(len(SUBSETS)), [f"{s} (n=100)" for s in SUBSETS])
        ax.set_title("without delays" if variant == "no_delay" else "with delays", color=INK, fontsize=11)
        ax.set_ylim(0, 105)
        _style(ax)
    axes[0].set_ylabel("safe success rate (%)", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("2D test sets: success with 95 % Wilson intervals", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    path = out / "three_way_2d_success.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def soc_differences(summary: dict, out: Path) -> Path:
    """Paired SoC difference of the DQN against each baseline on tasks both solved."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    pairs = (("cbs_adg_vs_dqn", -1, "DQN + VDN − CBS + ADG"), ("dqn_vs_rule", 1, "DQN + VDN − Rule"))
    for ax, (key, sign, title) in zip(axes, pairs):
        labels = []
        for i, (subset, variant) in enumerate((s, v) for s in SUBSETS for v in VARIANTS):
            c = summary["comparisons"][f"{subset}/{variant}/{key}"]["soc_exec"]
            mean, (a, b) = sign * c["mean_diff"], sorted((sign * c["ci95"][0], sign * c["ci95"][1]))
            ax.plot([a, b], [i, i], color=INK_2, linewidth=2, solid_capstyle="round")
            ax.plot(mean, i, "o", markersize=8, color=INK if variant == "delay" else "white",
                    markeredgecolor=INK, markeredgewidth=1.5)
            ax.text(b + 0.4, i, f"{mean:+.1f}  (n={c['n']})", va="center", fontsize=8, color=INK)
            labels.append(f"{subset} {'delay' if variant == 'delay' else 'no delay'}")
        ax.axvline(0, color=INK_2, linewidth=1)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_title(title, color=INK, fontsize=11)
        ax.set_xlabel("sum of costs difference (ticks; > 0: DQN slower)", color=INK)
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Paired SoC on tasks both methods solved (mean, 95 % bootstrap interval)", color=INK, fontsize=12)
    fig.tight_layout()
    path = out / "three_way_2d_soc_diff.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def training_curve(rows: list[dict], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ticks = [r["tick"] / 1000 for r in rows]
    val = [100 * r["val"]["success_rate"] for r in rows]
    train = [100 * r["train_success"] if r["train_success"] is not None else None for r in rows]
    ax.plot(ticks, val, color=COLOUR["cbs_adg"], linewidth=2, label="validation (greedy)")
    ax.plot(ticks, train, color=COLOUR["rule"], linewidth=2, label="training (ε-greedy, last 200 episodes)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    best = max(rows, key=lambda r: (r["val"]["success_rate"], -(r["val"]["soc_mean"] or 1e9)))
    ax.plot(best["tick"] / 1000, 100 * best["val"]["success_rate"], "o", markersize=9,
            color=COLOUR["cbs_adg"], markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"selected: {best['tick'] // 1000}k, {100 * best['val']['success_rate']:.1f} %",
                (best["tick"] / 1000, 100 * best["val"]["success_rate"]), xytext=(-120, -70),
                textcoords="offset points", fontsize=9, color=INK, arrowprops={"arrowstyle": "-", "color": INK_2})
    ax.set_xlabel("environment ticks (thousands)", color=INK)
    ax.set_ylabel("success rate (%)", color=INK)
    ax.set_xlim(0, ticks[-1] * 1.02)
    ax.set_ylim(0, 105)
    ax.set_title("DQN + VDN training, seed 0 (validation: 150 tasks × 2 variants)", color=INK, fontsize=11)
    _style(ax)
    fig.tight_layout()
    path = out / "dqn_training_curve.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


GAZEBO_KEEP = ("success", "failure", "completion_s", "makespan_exec_s", "soc_exec_s", "min_sep_m", "min_wall_m",
               "violations", "contacts", "estops", "blocks", "delays_fired", "shield_interventions",
               "decision_ms_mean", "planning_ms")
GAZEBO_ROWS = ("S1-0001", "S2-0010", "S3-0002", "H")


def failure_detail(log: dict) -> str | None:
    """Why a Gazebo run failed, in a few words (estop reason, wall contact, timeout)."""
    m = log["metrics"]
    if m.get("success"):
        return None
    estop = [e for e in log["events"] if e["type"] == "estop"]
    if estop:
        return estop[0]["data"]["reason"]
    contact = [e for e in log["events"] if e["type"] == "violation" and e["data"].get("contact")]
    if contact:
        c = contact[0]
        return f"{c['robot']} {c['data']['contact']} contact"
    return m.get("failure")


def gazebo_summary(run_dir: Path, retries: dict | None = None) -> dict:
    runs = []
    for path in sorted(run_dir.glob("*.json")):
        if path.name.endswith(".trace.json"):
            continue
        log = json.loads(path.read_text())
        m = log["metrics"]
        runs.append({"scenario": log["meta"]["scenario"], "method": log["meta"]["method"],
                     "variant": log["meta"]["variant"], "git_commit": log["meta"].get("git_commit"),
                     **{k: m.get(k) for k in GAZEBO_KEEP},
                     "cm_interventions": sum(v["count"] for v in m.get("cm_interventions", {}).values()),
                     "failure_detail": failure_detail(log),
                     "infra_retries": (retries or {}).get(path.stem, 0)})
    return {"run_dir": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
            "runs": runs}


def _short(detail: str) -> str:
    if "FollowPath aborted" in detail:
        return "Nav2 abort, F1 turn"
    if "contact" in detail:
        return "wall contact"
    return detail.split(":")[0]


def gazebo_times(summary: dict, out: Path) -> Path:
    """Completion time of every Gazebo run; failed runs marked with their cause."""
    runs = {(r["scenario"], r["variant"], r["method"]): r for r in summary["runs"]}
    rows = [(s, v) for s in GAZEBO_ROWS for v in (VARIANTS if s != "H" else ("delay",))]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    height = 0.26
    top = 0.0
    for i, (scenario, variant) in enumerate(rows):
        for k, method in enumerate(METHODS):
            y = i + (k - 1) * (height + 0.02)
            r = runs.get((scenario, variant, method))
            if r is None:
                continue
            if r["success"]:
                ax.barh(y, r["completion_s"], height, color=COLOUR[method], edgecolor="white", linewidth=2)
                ax.text(r["completion_s"] + 3, y, f"{r['completion_s']:.0f} s", va="center", fontsize=8, color=INK)
                top = max(top, r["completion_s"])
            else:
                ax.barh(y, 6, height, color="white", edgecolor=COLOUR[method], linewidth=1.5, hatch="///")
                ax.text(10, y, f"✗ {_short(r['failure_detail'] or r['failure'])}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [f"{s} {'delay' if v == 'delay' else 'no delay'}" for s, v in rows])
    ax.invert_yaxis()
    ax.set_xlabel("completion time (s, simulated)", color=INK)
    ax.set_xlim(0, top * 1.15)
    fig.suptitle("Gazebo: three TurtleBot3s through Nav2, one run per cell (✗ = failed)", color=INK, fontsize=11,
                 y=0.98)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=COLOUR[m], label=LABEL[m]) for m in METHODS]
    handles.append(Patch(facecolor="white", edgecolor=INK_2, hatch="///", label="failed (outline: method)"))
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.945))
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path = out / "gazebo_final_times.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "figures" / "challenge2")
    parser.add_argument("--gazebo", type=Path, help="rebuild docs/gazebo_final_summary.json from this run folder")
    parser.add_argument("--retries", type=Path, help="JSON {run name: infrastructure retries} for --gazebo")
    args = parser.parse_args(argv)
    if args.gazebo:
        retries = json.loads(args.retries.read_text()) if args.retries else {}
        text = json.dumps(gazebo_summary(args.gazebo.resolve(), retries), indent=1) + "\n"
        (DOCS / "gazebo_final_summary.json").write_text(text)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((DOCS / "three_way_2d_summary.json").read_text())
    rows = [json.loads(line) for line in (DOCS / "dqn_seed0_training_log.jsonl").read_text().splitlines()]
    paths = [success_rates(summary, args.out), soc_differences(summary, args.out), training_curve(rows, args.out)]
    gazebo = DOCS / "gazebo_final_summary.json"
    if gazebo.exists():
        paths.append(gazebo_times(json.loads(gazebo.read_text()), args.out))
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
