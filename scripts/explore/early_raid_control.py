#!/usr/bin/env python3
"""Limit raids to physical neighbors for ten rounds while leaving passage alone."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.explore.run_minimal import ARMS, OUT, Island, SimulationConfig, write_h5_with_scales
from scripts.explore.early_minimal import PASSAGE, read_baseline
import h5py
import numpy as np
from scipy.stats import binomtest

LIMIT = 10
ROUNDS = 20
SETTINGS = ("closed", "closed_limited", "open", "open_limited")
FIELDS = ("population", "births", "deaths", "food_gifts", "raids", "distant_raids")
PATH = OUT / "early_control.h5"


class LocalRaids(Island):
    """Use the same contacts for every action except early attacks."""

    def _find_targets(self, member, target_list, decision_name, *args, **kwargs):
        if decision_name == "attack" and self.current_round < LIMIT:
            neighbors = self.borders[member.id]
            target_list = [t for t in target_list
                           if (t[-1] if isinstance(t, tuple) else t).id in neighbors]
        return super()._find_targets(member, target_list, decision_name, *args, **kwargs)


def trial(task):
    side, setting, seed = task
    config = SimulationConfig.preset("minimal", land_shape=(side, side),
                                     init_member_num=(side // 4) ** 2, random_seed=seed,
                                     **ARMS[PASSAGE[setting // 2]])
    world = (LocalRaids if setting % 2 else Island)(config=config)
    result = np.zeros((ROUNDS, len(FIELDS)))
    for t in range(ROUNDS):
        if not world.current_member_num:
            break
        borders = {m.id: set(world.land.member_borders(m)) for m in world.current_members}
        if setting % 2:
            world.borders = borders
        world.step()
        events = world.last_round_events
        raids = [e for e in events if e["type"] == "attack"]
        result[t] = (world.current_member_num, sum(e["type"] == "birth" for e in events),
                     sum(e["type"] == "death" for e in events),
                     sum(e["type"] == "offer" and e["phase"] != "reproduce" for e in events),
                     len(raids), sum(e["target_id"] not in borders[e["actor_id"]] for e in raids))
    return result


def simulate(sides, seeds, workers):
    tasks = [(int(side), j, int(seed)) for side in sides for j in range(len(SETTINGS))
             for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = []
        for i, result in enumerate(pool.map(trial, tasks), 1):
            values.append(result)
            if i % 8 == 0:
                print(f"[{i}/{len(tasks)}] paired trials", flush=True)
    shape = (len(sides), len(SETTINGS), len(seeds), ROUNDS, len(FIELDS))
    array = np.array(values).reshape(shape)
    return {k: array[..., i] for i, k in enumerate(FIELDS)}


def validate(data, baseline, founders):
    for key, values in data.items():
        if not np.all(np.isfinite(values) & (values >= 0) & (values == np.floor(values))):
            raise ValueError(f"Invalid counts for {key}")
        if key in baseline and not np.array_equal(values[:, ::2], baseline[key][..., :ROUNDS]):
            raise ValueError(f"Baseline replay differs for {key}")
        if not np.array_equal(values[:, 0], values[:, 1]):
            raise ValueError(f"Closed control differs for {key}")
    population = founders[:, None, None, None] + np.cumsum(data["births"]-data["deaths"], axis=-1)
    if not np.array_equal(population, data["population"]):
        raise ValueError("Population records do not balance")
    distant = data["distant_raids"]
    if distant[:, :2].any() or distant[:, 3, :, :LIMIT].any() or (distant > data["raids"]).any():
        raise ValueError("Unexpected distant raid counts")
    if not distant[:, 2, :, :LIMIT].any() or not distant[:, 3, :, LIMIT:].any():
        raise ValueError("Missing distant raids in an unrestricted window")


def analyze(data, sides, founders, plot):
    pop = data["population"]
    metrics = {"trials": pop[..., -1].size, "rounds": ROUNDS, "restricted_rounds": LIMIT}
    if plot:
        from scripts.explore.plot_minimal import chart, save, INK, TEAL, RUST
        fig, ax = chart("The population gap shrinks when distant raids return",
                        "Both islands allow travel. Only one limits raids to neighbors through round 10.",
                        "Extra residents on average",
                        "Each line averages 32 paired starts. Above zero, more residents remain with the early limit.")
        ax.axhline(0, color=INK, lw=1)
        ax.axvspan(0, LIMIT, color="#e8f4f0", zorder=-1)
        ax.axvline(LIMIT, color=INK, lw=1, ls="--")
        ax.text(0.25, 0.93, "Local raids only", ha="center", transform=ax.transAxes, color=INK)
        ax.text(0.75, 0.93, "Distant raids allowed again", ha="center", transform=ax.transAxes, color=INK)
    for i, (side, n) in enumerate(zip(sides, founders)):
        for j in (2, 3):
            for start, end in ((0, LIMIT), (LIMIT, ROUNDS)):
                name = f"{side}_{SETTINGS[j]}_{end}"
                metrics[f"population_{name}"] = pop[i, j, :, end-1].mean()
                for key in ("raids", "distant_raids"):
                    metrics[f"{key}_per_founder_{name}"] = data[key][i, j, :, start:end].sum(-1).mean()/n
        delta = np.sort(pop[i, 3, :, -1] - pop[i, 2, :, -1])
        wins, losses = np.count_nonzero(delta > 0), np.count_nonzero(delta < 0)
        ties = delta.size - wins - losses
        p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        for key, value in (("more", wins), ("fewer", losses), ("ties", ties), ("sign_p", p),
                           ("mean_difference", delta.mean()), ("median_difference", np.median(delta))):
            metrics[f"{key}_{side}"] = value
        if plot:
            means = (pop[i, 3] - pop[i, 2]).mean(axis=0)
            color = (TEAL, RUST)[i]
            ax.plot(range(ROUNDS+1), np.r_[0, means], lw=2.5, color=color, label=f"{side} × {side}")
            for t in (LIMIT, ROUNDS):
                y = means[t-1]
                ax.plot(t, y, "o", color=color, clip_on=False)
                ax.annotate(f"{y:+.1f}", (t, y), xytext=(-5, 7),
                            textcoords="offset points", ha="right",
                            weight="bold", color=color)
    if plot:
        ax.set_xlim(0, ROUNDS)
        ax.set_ylim(-0.7, 14.5)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Round", color=INK)
        ax.legend(frameon=False, loc="center right", bbox_to_anchor=(0.98, 0.59))
        save(fig, OUT / "early_control.png")
    print("METRICS_JSON: " + json.dumps({k: float(v) for k, v in metrics.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    sides, seeds, founders, baseline = read_baseline()
    axes = {"side": {"values": sides}, "arm": {"values": list(SETTINGS)},
            "seed": {"values": seeds}, "round": {"values": np.arange(1, ROUNDS+1)}}
    if not args.plot_only:
        if PATH.exists():
            parser.error(f"Preserving {PATH}. Use --plot-only to analyze it.")
        data = simulate(sides, seeds, args.workers)
        validate(data, baseline, founders)
        meta = {key: {"dims": list(axes), "attrs": {"units": "residents" if key == "population"
                                                   else "events per round"}} for key in FIELDS}
        write_h5_with_scales(PATH, data, axes, meta, {
            "preset": "minimal", "restricted_rounds": LIMIT, "founders": "(side // 4) ** 2",
            "limited": "Attack targets must share a start-of-round border for the first ten rounds.",
        })
    with h5py.File(PATH, "r") as f:
        for name, expected in axes.items():
            axis = f[f"axes/{name}"]
            actual = axis.asstr()[:] if name == "arm" else axis[:]
            if not np.array_equal(actual, expected["values"]):
                raise ValueError(f"Unexpected {name} axis")
        data = {k: f[f"results/{k}"][:] for k in FIELDS}
    validate(data, baseline, founders)
    print(f"Data: {PATH.relative_to(ROOT)}")
    analyze(data, sides, founders, args.plot_only)


if __name__ == "__main__":
    main()
