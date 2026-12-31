#!/usr/bin/env python3
"""Compare early events on paired minimal islands with open and closed passage."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "runs/minimal/baseline.h5"
FIGURE = ROOT / "runs/minimal/early_raids.png"
EVENTS = ("raids", "food_gifts", "births")
WINDOWS = ((1, 5), (1, 10), (1, 20), (11, 20))
PASSAGE = ("local_closed", "local_open")
CAPTION = (
    "Each dot is one matched starting island, comparing all-open with all-closed "
    "borders while direct neighbors can mate in both cases. The vertical axis shows "
    "the difference in cumulative raid events per founder. Horizontal bars mark "
    "the median for 32 pairs per size, and shading marks the first ten rounds."
)


def read_baseline():
    """Read named axes and verify the paired intervention and its count records."""
    with h5py.File(BASELINE, "r") as data:
        axes = data["axes"]
        sides, seeds, rounds = (axes[key][:] for key in ("side", "seed", "round"))
        arms = axes["arm"].asstr()[:].tolist()
        if (sides.tolist() != [16, 20] or seeds.tolist() != list(range(71000, 71032))
                or rounds.tolist() != list(range(1, 301))):
            raise ValueError("Unexpected baseline size, seed or round axes")
        if data.attrs["preset"] != "minimal" or data.attrs["founders"] != "(side // 4) ** 2":
            raise ValueError("Unexpected baseline preset or founder density")
        overrides = json.loads(data.attrs["overrides"])
        if any(overrides[arm] != {"static_clear_prob": p} for p, arm in enumerate(PASSAGE)):
            raise ValueError("The paired arms should differ only in passage")
        closed, opened = (arms.index(arm) for arm in PASSAGE)
        permit_closed, permit_open = (arms.index(arm) for arm in ("permit_closed", "permit_open"))
        records = {}
        for key in (*EVENTS, "population", "deaths"):
            field = data[f"results/{key}"]
            if tuple(dim.label for dim in field.dims) != ("side", "arm", "seed", "round"):
                raise ValueError(f"Unexpected axes for {key}")
            values = field[:]
            if not np.all(np.isfinite(values) & (values >= 0) & (values == np.floor(values))):
                raise ValueError(f"Invalid event or population counts for {key}")
            if not np.array_equal(values[:, opened], values[:, permit_open]):
                raise ValueError(f"Fully open mating controls disagree for {key}")
            if key == "births" and values[:, permit_closed].any():
                raise ValueError("Birth recorded when mating requires a pass and all borders are closed")
            records[key] = values[:, [closed, opened]]

    founders = (sides // 4) ** 2
    population = records["population"]
    initial_population = np.broadcast_to(founders[:, None, None, None], population[..., :1].shape)
    start_population = np.concatenate((initial_population, population[..., :-1]), axis=-1)
    if not np.array_equal(population, start_population + records["births"] - records["deaths"]):
        raise ValueError("Round-by-round population changes do not balance")
    if any(np.any(values[start_population == 0]) for values in records.values()):
        raise ValueError("Found events after extinction")
    return sides, seeds, founders, records


def paired_sign(difference):
    wins = np.count_nonzero(difference > 0)
    losses = np.count_nonzero(difference < 0)
    ties = difference.size - wins - losses
    non_ties = wins + losses
    p_value = binomtest(wins, non_ties, alternative="two-sided").pvalue if non_ties else 1.0
    return {"open_higher": wins, "closed_higher": losses, "ties": ties, "sign_p": p_value}


def analyze(sides, seeds, founders, records):
    metrics = {"pairs_per_size": len(seeds), "first_seed": seeds[0], "last_seed": seeds[-1],
               "primary_window_rounds": 10}
    raid_differences = {}
    for index, (side, n_founders) in enumerate(zip(sides, founders)):
        metrics[f"founders_{side}"] = n_founders
        for start, end in WINDOWS:
            for event in EVENTS:
                closed, opened = records[event][index, :, :, start - 1:end].sum(axis=-1)
                difference = opened - closed
                per_founder = difference / n_founders
                summary = {
                    "closed_mean_per_founder": closed.mean() / n_founders,
                    "open_mean_per_founder": opened.mean() / n_founders,
                    "mean_difference_per_founder": per_founder.mean(),
                    "median_difference_per_founder": np.median(per_founder),
                    "min_difference_per_founder": per_founder.min(),
                    "max_difference_per_founder": per_founder.max(),
                    **paired_sign(difference),
                }
                metrics.update({f"{event}_{side}_r{start}_{end}_{key}": value
                                for key, value in summary.items()})
                print(f"{side}×{side} rounds {start}–{end:2} {event:10} "
                      f"closed/open mean per founder {summary['closed_mean_per_founder']:.3f} / "
                      f"{summary['open_mean_per_founder']:.3f}; "
                      f"open higher/closed higher/ties {summary['open_higher']}/"
                      f"{summary['closed_higher']}/{summary['ties']}; p={summary['sign_p']:.6g}")
                if event == "raids":
                    raid_differences[side, start, end] = per_founder

        for end in (10, 20, 200, 300):
            closed, opened = records["population"][index, :, :, end - 1]
            metrics.update({f"population_{side}_r{end}_{arm}_extinct": np.count_nonzero(pop == 0)
                            for arm, pop in zip(PASSAGE, (closed, opened))})
            metrics.update({f"population_{side}_r{end}_{arm}_at_least_three": np.count_nonzero(pop >= 3)
                            for arm, pop in zip(PASSAGE, (closed, opened))})
            print(f"{side}×{side} round {end}: {np.count_nonzero(closed >= 3)} closed and "
                  f"{np.count_nonzero(opened >= 3)} open islands have at least three residents")

    return metrics, raid_differences


def plot(sides, raid_differences):
    from plot_minimal import INK, RUST, TEAL, chart, save

    figure, ax = chart(
        "When do open borders bring more raids?",
        "32 matched starts per map size. Direct neighbors can mate under both border rules.",
        "Raids per founder, open minus closed",
        "One dot per matched start. Bars mark medians. Shading marks the ten-round comparison.",
    )
    figure.subplots_adjust(top=0.76, bottom=0.17)
    ax.axvspan(0.54, 1.46, color="#edf3f5", zorder=0)
    ax.axhline(0, color=INK, linewidth=1, zorder=2)
    for side, offset, color in zip(sides, (-0.20, 0.20), (TEAL, RUST)):
        for center, end in enumerate((5, 10, 20)):
            differences = np.sort(raid_differences[side, 1, end])
            x = center + offset
            ax.scatter(x + np.linspace(-0.155, 0.155, differences.size), differences,
                       s=22, color=color, alpha=0.76, edgecolors="white", linewidths=0.35,
                       label=f"{side} × {side} cells" if center == 0 else None, zorder=3)
            ax.hlines(np.median(differences), x - 0.13, x + 0.13, color=color,
                      linewidth=3.0, zorder=4)
    ax.set_xlim(-0.51, 2.51)
    ax.set_xticks(range(3), ["Rounds 1–5", "Rounds 1–10", "Rounds 1–20"])
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)
    save(figure, FIGURE)
    print(f"Figure caption: {CAPTION}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Render the figure from the saved baseline")
    args = parser.parse_args()
    print("[1/3] Read and validate matched baseline islands", flush=True)
    sides, seeds, founders, records = read_baseline()
    print("[2/3] Compare event counts within each starting island", flush=True)
    metrics, raid_differences = analyze(sides, seeds, founders, records)
    if args.plot_only:
        print("[3/3] Render paired raid differences", flush=True)
        plot(sides, raid_differences)
    else:
        print("[3/3] Report map-size comparisons and endpoint checks", flush=True)
    print("METRICS_JSON: " + json.dumps({key: float(value) for key, value in metrics.items()}), flush=True)


if __name__ == "__main__":
    main()
