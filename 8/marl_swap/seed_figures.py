"""Regenerate the two-column P2.4 and P2.5 figures from seed_report outputs."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from marl_swap.seed_report import DOCS, LAB8, arena, bm, DqnPolicy, replay

OUT = LAB8 / "figures/challenge2"
BLUE, GOLD, GREEN, GREY = "#005990", "#AD4B00", "#00765A", "#555569"
METHODS = [
    ("full", "DQN + VDN", BLUE, "o"),
    ("restricted", "Restricted DQN", GOLD, "s"),
    ("cbs", "CBS-200K + ADG", GREEN, "D"),
    ("rule", "Rule", GREY, "^"),
]


def panels(n, **kwargs):
    fig, axes = plt.subplots(1, n, figsize=(7.1, 2.55), **kwargs)
    fig.subplots_adjust(left=.075, right=.975, bottom=.195, top=.758, wspace=.36)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, pad=3)
        ax.grid(axis="y", lw=.5, color="#DDE3E7")
    return fig, axes


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{fmt}", dpi=300)
    plt.close(fig)


def comparison(result):
    fig, (left, right) = panels(2, gridspec_kw={"width_ratios": (1.1, 1)})
    fig.subplots_adjust(wspace=.53)
    groups = ["S1", "S2", "S3", "all"]
    for i, (key, label, color, marker) in enumerate(METHODS):
        rates = [100*result[g][key]/result[g]["n"] for g in groups]
        left.plot(np.arange(4)+(i-1.5)*.16, rates, marker, ms=5, color=color, label=label)
    left.set(xticks=range(4), xticklabels=["S1", "S2", "S3", "All"],
             ylabel="Success (%)", ylim=(0, 105), yticks=range(0, 101, 20),
             xlabel="200 episodes per subset")
    left.set_title("(a)  Completion by task type", loc="left")
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", ncol=4,
               handletextpad=.3, columnspacing=1.5)
    right.set_title("(b)  Cost on shared successes", loc="left")
    right.set(xlabel="Mean sum of costs (ticks)", xlim=(43, 63), ylim=(2.5, -.5),
              yticks=range(3), xticks=[45, 50, 55, 60])
    right.grid(False)
    right.grid(axis="x", lw=.5, color="#DDE3E7")
    labels = []
    for i, (key, label, color, marker) in enumerate(METHODS[1:]):
        pair = result["all"]["vs_"+key]
        x, y = pair["first_cost"], pair["second_cost"]
        labels.append(f"{label.split()[0]}\n(n = {pair['both']})")
        right.plot([x, y], [i, i], color="#A2ACB4", lw=1.5)
        for cost, c, m, offset, align in [(x, BLUE, "o", 5, "left"), (y, color, marker, -5, "right")]:
            right.plot(cost, i, m, ms=5, color=c)
            right.annotate(f"{cost:.1f}", (cost, i), xytext=(offset, 0), textcoords="offset points",
                           ha=align, va="center", color=c)
    right.set_yticklabels(labels)
    save(fig, "p24_comparison")


def examples():
    fig, axes = panels(3)
    fig.subplots_adjust(wspace=.25)
    policy = DqnPolicy.load(bm.DATA_DIR/"dqn_vdn_seed0.npz")
    tasks = {t.id: t for t in bm.load_subset(bm.subset_path("S1"))}
    for ax, suffix, title in zip(axes, ["0038", "0027", "0062"],
                                 ["(a)  Detour", "(b)  Reversal", "(c)  Both fail"]):
        task = tasks["S1-"+suffix]
        ax.set_title(title + "  /  " + task.id, loc="left")
        for restricted, (_, label, color, _) in enumerate(METHODS[:2]):
            trace = []
            m = replay(arena(), task, False, policy, restricted, trace)
            ax.plot(trace[:37], "--" if restricted else "-", color=color, label=label, lw=1.4)
            if m["success"]:
                ax.plot(m["ticks"], 0, "o", color=color, ms=4)
        ax.set(xlabel="Execution tick", xticks=[0, 12, 24, 36], xlim=(0, 36),
               ylim=(-1.5, 16 if suffix == "0038" else 36))
    axes[0].set_ylabel("Remaining distance (cells)")
    axes[0].annotate("+3", (3, 13), xytext=(9, 14), color=BLUE, va="center",
                     arrowprops=dict(arrowstyle="->", lw=.7, color=BLUE))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2)
    save(fig, "p24_cases")


def robustness(report, curve):
    fig, (left, right) = panels(2, gridspec_kw={"width_ratios": (1.3, 1)})
    fig.subplots_adjust(wspace=.34)
    left.set_title("(a)  Validation during training", loc="left")
    left.set(xlabel="Training ticks (millions)", ylabel="Success (%)",
             xlim=(0, 1.03), ylim=(-5, 108), yticks=range(0, 101, 20))
    right.set_title("(b)  Frozen test set", loc="left")
    right.set(xlabel="Training seed", xticks=range(3), xlim=(-.45, 2.45),
              ylim=(40, 106), yticks=range(40, 101, 10), ylabel="Success (%)")
    for seed, color, marker in zip(report["test"], [BLUE, GOLD, GREEN], ["o", "s", "D"]):
        rows = [r for r in curve if r["seed"] == seed]
        x = np.array([int(r["tick"]) for r in rows])/1e6
        y = np.array([int(r["validation_success"]) for r in rows])/3
        best, = [i for i, r in enumerate(rows) if int(r["selected"])]
        left.plot(x, y, lw=1, ls=["-", "-.", "--"][int(seed)], color=color, label=f"Seed {seed}")
        left.plot(x[best], y[best], marker, ms=5.5, mec=color, mfc="white", mew=1.3)
        result = report["test"][seed]["all"]
        lo, hi = [100*result[k]/result["n"] for k in ("restricted", "full")]
        right.plot([int(seed)]*2, [lo, hi], color="#ACB5BC", lw=1.5)
        for rate, m, dy in [(hi, "o", 5), (lo, "s", 5)]:
            right.plot(int(seed), rate, m, color=color, ms=5)
            right.annotate(f"{rate:.1f}", (int(seed), rate), xytext=(0, dy),
                           textcoords="offset points", ha="center", color=color)
    for key, label, color, style in [("cbs", "CBS", GREY, "--"), ("rule", "Rule", GREY, ":")]:
        y = 100*result[key]/result["n"]
        right.axhline(y, color=color, ls=style, lw=.9)
        right.text(2.43, y-1, label, color=color, va="top", ha="right", fontsize=7)
    left.legend(loc="center", bbox_to_anchor=(.55, .35), handlelength=1.8)
    fig.text(.26, .935, "Open marks show selected checkpoints", ha="center")
    for x, m, label in [(.69, "o", "DQN + VDN"), (.86, "s", "Restricted")]:
        right.plot(x, .95, m, transform=fig.transFigure, clip_on=False, color=GREY, ms=4)
        fig.text(x+.015, .935, label)
    save(fig, "p25_seeds")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--original", action="store_true")
    args = cli.parse_args()
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .6, "legend.frameon": False, "pdf.fonttype": 42})
    if args.original:
        comparison(json.loads((DOCS/"p24_summary.json").read_text())["test"]["0"])
        examples()
    else:
        with (DOCS/"p25_validation.csv").open() as stream:
            robustness(json.loads((DOCS/"p25_summary.json").read_text()), list(csv.DictReader(stream)))


if __name__ == "__main__":
    main()
