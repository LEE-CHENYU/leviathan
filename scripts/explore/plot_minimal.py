"""Plot survival and paired outcomes for the two minimal-island controls."""

from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "minimal"
INK = "#183348"
TEAL = "#007565"
RUST = "#b74b26"
COLORS = [INK, "#487cbb", "#907347", TEAL, RUST]


def matched(x, y):
    """Count discordant seed pairs. The exact sign test conditions on their total."""
    a, b = (x >= 3), (y >= 3)
    wins, losses = int((a & ~b).sum()), int((b & ~a).sum())
    return wins, losses, binomtest(wins, wins + losses).pvalue if wins + losses else 1.0


def chart(title, subtitle, ylabel, footnote):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.subplots_adjust(top=0.76, bottom=0.22, left=0.115, right=0.965)
    fig.text(0.065, 0.906, title, fontsize=17, weight="bold", color=INK)
    fig.text(0.065, 0.839, subtitle, fontsize=11, color=INK)
    fig.text(0.065, 0.064, footnote, fontsize=10, color=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cfdae0")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3eaed")
    ax.tick_params(length=0, pad=9, colors=INK)
    ax.set_ylabel(ylabel, labelpad=10, color=INK)
    return fig, ax


def survival(ax, x, pop, label, color):
    n = pop.shape[-1]
    counts = (pop >= 3).sum(axis=-1)
    rates = counts / n
    intervals = np.array([binomtest(int(k), n).proportion_ci(method="wilson") for k in counts])
    ax.errorbar(x, rates, yerr=np.abs(intervals.T-rates), marker="o", markersize=7,
                ls="none", capsize=4, color=color, label=label)
    for pos, ci, k in zip(x, intervals, counts):
        ax.text(pos, ci[1] + 0.04, str(k), ha="center", weight="bold", color=color)
    ax.set_ylim(-0.035, 1.13)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def save(fig, path):
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)
    print(f"Figure: {path.relative_to(ROOT)}", flush=True)


def plot(data, sides, name):
    from scripts.explore.run_minimal import arm_index
    n, rounds = data["population"].shape[-2:]
    pop = data["population"][..., -1]
    fig, ax = chart("Can families survive a closed border?",
                    f"{n} starting islands per setting   /   At least three residents at round {rounds}",
                    "Share of islands surviving",
                    "Labels count surviving islands. Bars show 95% Wilson intervals for each setting.")
    x = np.array([0, 1, 2, 3.6, 4.6, 5.6])
    for key, dx, color, label in [
        ("permit", -0.16, RUST, "Mating requires a pass"),
        ("local", 0.16, TEAL, "Direct neighbors can mate"),
    ]:
        cols = [arm_index(f"{key}_{k}") for k in ("closed", "quarter", "open")]
        survival(ax, x+dx, pop[:, cols].reshape(-1, n), label, color)
    ax.set_xticks(x, ["Closed", "25%", "Open"] * 2)
    ax.axvline(2.8, color="#cfdae0")
    for pos, side in zip((1, 4.6), sides):
        ax.text(pos, -0.235, f"{side} × {side}   ·   passage probability", ha="center",
                transform=ax.get_xaxis_transform(), color=INK)
    ax.legend(frameon=False, ncol=2, loc="upper center")
    save(fig, OUT / f"{name}_families.png")

    fig, ax = chart("What changes when passes go to different neighbors?",
                    f"Each dot is one of {n} paired starting islands per size at round {rounds}.",
                    "Difference in residents", "Above zero, more residents survived when owners chose who could cross.")
    ax.axhline(0, color=INK, linewidth=1)
    for i, side in enumerate(sides):
        x, y = pop[i, arm_index("selective")], pop[i, arm_index("shuffled")]
        wins, losses, p = matched(x, y)
        delta = np.sort(x - y)
        ax.scatter(i + np.linspace(-0.31, 0.31, len(delta)), delta, s=32, edgecolor="white",
                   linewidth=0.5, color=np.where(delta > 0, TEAL, np.where(delta < 0, RUST, "#8698a4")))
        ax.text(i, -0.18, f"Chose only  {wins}    /    Shuffled only  {losses}",
                transform=ax.get_xaxis_transform(), ha="center", color=INK, fontsize=10)
        print(f"{side}: paired survival counts {wins} vs {losses}, exact p={p:.6f}")
    ax.set_xlim(-0.5, len(sides)-0.5)
    ax.set_xticks(range(len(sides)), [f"{i} × {i}" for i in sides])
    save(fig, OUT / f"{name}_selection.png")


def replication():
    import h5py
    from scripts.explore.replicate_minimal import BLOCKS, SIDES, RULES, check
    blocks = []
    for host in BLOCKS:
        path = OUT / f"replication_{host.lower()}.h5"
        check(path, host)
        with h5py.File(path, "r") as f:
            blocks.append(f["results/population"][..., -1])
    pop = np.concatenate(blocks, axis=2)
    n = pop.shape[-1]
    fig, ax = chart("Passage on larger islands",
                    f"{n} new starting islands per setting   /   At least three residents at round 300",
                    "Share of islands surviving",
                    "Local mating is always allowed. Labels count surviving islands. Bars show 95% Wilson intervals.")
    x = np.arange(len(RULES))
    metrics = {}
    for i, side in enumerate(SIDES):
        survival(ax, x + (i-0.5)*0.31, pop[i], f"{side} × {side}", COLORS[i])
        for j, rule in enumerate(RULES):
            metrics[f"survival_{side}_{rule}"] = float((pop[i, j] >= 3).mean())
        a, b = pop[i, RULES.index("selective")], pop[i, RULES.index("shuffled")]
        wins, losses, p = matched(a, b)
        metrics.update({f"choice_only_{side}": float(wins), f"shuffle_only_{side}": float(losses),
                        f"exact_p_{side}": float(p)})
    ax.set_xticks(x, ["Closed", "25% chance", "Open", "Owner chooses", "Shuffled"])
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.13))
    save(fig, OUT / "large_islands.png")
    print("METRICS_JSON: " + json.dumps(metrics))


if __name__ == "__main__":
    replication()
