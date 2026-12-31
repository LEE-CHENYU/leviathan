#!/usr/bin/env python3
"""Test local mating and selective passage on paired minimal islands."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evolutionary import Island, SimulationConfig
from scripts.explore.remote_runner import write_h5_with_scales

# The two fully open arms are an exact paired negative control.
ARMS = {
    "permit_closed": dict(adjacent_reproduction=False, static_clear_prob=0.0),
    "local_closed": dict(static_clear_prob=0.0),
    "permit_quarter": dict(adjacent_reproduction=False, static_clear_prob=0.25),
    "local_quarter": dict(static_clear_prob=0.25),
    "permit_open": dict(adjacent_reproduction=False, static_clear_prob=1.0),
    "local_open": dict(static_clear_prob=1.0),
    "selective": {},
    "shuffled": dict(shuffle_neighbor_permissions=True),
}
FIELDS = ("population", "births", "deaths", "raids", "food_gifts", "land_gifts",
          "food_endowments", "land_endowments", "changed_permissions")
OUT = ROOT / "runs" / "minimal"


def trial(task):
    side, seed, arm, rounds = task
    config = SimulationConfig.preset("minimal", land_shape=(side, side),
                                     init_member_num=(side // 4) ** 2,
                                     random_seed=seed, **ARMS[arm])
    world = Island(config=config)
    results = np.zeros((rounds, len(FIELDS)), dtype=np.float64)
    for t in range(rounds):
        initial = world.current_member_num
        if not initial:
            break
        world.step()
        counts = {key: 0 for key in FIELDS}
        for event in world.last_round_events:
            kind = event["type"]
            if kind in ("offer", "offer_land"):
                asset = "food" if kind == "offer" else "land"
                reason = "endowments" if event["phase"] == "reproduce" else "gifts"
                counts[f"{asset}_{reason}"] += 1
            elif kind in ("birth", "death", "attack"):
                counts[{"birth": "births", "death": "deaths", "attack": "raids"}[kind]] += 1
        counts["population"] = world.current_member_num
        counts["changed_permissions"] = world.last_changed_permissions
        if initial + counts["births"] - counts["deaths"] != counts["population"]:
            raise RuntimeError(f"Unbalanced population at round {t+1}, {task}")
        results[t] = [counts[k] for k in FIELDS]
    return results


def arm_index(name):
    return list(ARMS).index(name)


def validate(data):
    for k, v in data.items():
        if not np.all(np.isfinite(v) & (v >= 0)):
            raise ValueError(f"Invalid values in {k}")
        if not np.array_equal(v[:, arm_index("local_open")], v[:, arm_index("permit_open")]):
            raise ValueError(f"Fully open rules should agree for {k}")
    if data["births"][:, arm_index("permit_closed")].any():
        raise ValueError("Birth despite a closed mating gate")
    if data["population"].shape[-1] >= 100 and data["population"][:, 0, :, 99:].any():
        raise ValueError("Founders survived the age limit without births")


def run(args, path):
    sides = [16, 20]
    seeds = list(range(args.start_seed, args.start_seed + args.seeds))
    tasks = [(side, seed, arm, args.rounds) for seed in seeds for side in sides for arm in ARMS]
    shape = (len(sides), len(ARMS), len(seeds), args.rounds)
    data = {k: np.full(shape, np.nan, dtype=np.float64) for k in FIELDS}
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for index, (task, result) in enumerate(zip(tasks, workers.map(trial, tasks)), 1):
            side, seed, arm, _ = task
            for col, key in enumerate(FIELDS):
                data[key][sides.index(side), arm_index(arm), seeds.index(seed)] = result[:, col]
            print(f"[{index}/{len(tasks)}] {side}x{side} seed {seed} {arm} "
                  f"final population {int(result[-1, 0])} ({time.monotonic()-start:.1f}s)", flush=True)
    validate(data)
    axes = {"side": {"values": sides}, "arm": {"values": list(ARMS)},
            "seed": {"values": seeds}, "round": {"values": np.arange(1, args.rounds + 1)}}
    meta = {key: {"dims": list(axes), "attrs": {"units": "residents" if key == "population"
                                               else "events per round"}} for key in FIELDS}
    write_h5_with_scales(path, data, axes, meta, {
        "preset": "minimal", "overrides": ARMS, "founders": "(side // 4) ** 2",
        "cutoff": "After true extinction records are zero. Pairs continue to play.",
        "elapsed_seconds": time.monotonic() - start,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--start-seed", type=int, default=71000)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--name", choices=("pilot", "baseline", "replication"), default="baseline")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    path = OUT / f"{args.name}.h5"
    if not args.plot_only:
        if path.exists():
            parser.error(f"Preserving existing data at {path}. Use --plot-only to analyze it.")
        if min(args.workers, args.seeds, args.rounds) < 1:
            parser.error("Workers, seeds and rounds must be positive.")
        run(args, path)
    with h5py.File(path, "r") as f:
        sides = f["axes/side"][:]
        data = {key: f["results"][key][:] for key in FIELDS}
        if f["axes/arm"].asstr()[:].tolist() != list(ARMS):
            raise ValueError("Unexpected arm ordering")
        validate(data)
        elapsed = float(f.attrs["elapsed_seconds"])
    pop = data["population"][..., -1]
    metrics = {"trials": float(pop.size), "rounds": float(data["population"].shape[-1]),
               "seconds": elapsed, "closed_permit_births": float(data["births"][:, 0].sum()),
               "changed_permissions": float(data["changed_permissions"].sum()),
               "open_population_max_error": float(abs(pop[:, 4] - pop[:, 5]).max())}
    for i, side in enumerate(sides):
        for j, arm in enumerate(ARMS):
            metrics[f"survival_{side}_{arm}"] = float((pop[i, j] >= 3).mean())
            metrics[f"population_{side}_{arm}"] = float(pop[i, j].mean())
    print(f"Data: {path.relative_to(ROOT)}")
    if args.plot_only:
        from scripts.explore.plot_minimal import plot
        plot(data, sides, args.name)
    print("METRICS_JSON: " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
