#!/usr/bin/env python3
"""Repeat the minimal passage comparison with fresh founders on larger islands."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.explore.run_minimal import ARMS, FIELDS, OUT, trial
from scripts.explore.remote_runner import write_h5_with_scales
import h5py
import numpy as np

SIDES = (24, 28)
RULES = ("local_closed", "local_quarter", "local_open", "selective", "shuffled")
BLOCKS = {"Mononoke": range(72000, 72012), "Haku": range(72012, 72016)}
ROUNDS = 300


def compute(host, block, workers, path):
    seeds = BLOCKS[block]
    shape = (len(SIDES), len(RULES), len(seeds), ROUNDS)
    arrays = {key: np.full(shape, np.nan, dtype=np.float64) for key in FIELDS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(trial, (side, seed, rule, ROUNDS)): (i, j, k)
            for j, rule in enumerate(RULES)
            for i, side in enumerate(SIDES)
            for k, seed in enumerate(seeds)
        }
        for count, future in enumerate(as_completed(pending), 1):
            i, j, k = pending[future]
            result = future.result()
            for col, key in enumerate(FIELDS):
                arrays[key][i, j, k] = result[:, col]
            print(f"[{count}/{len(pending)}] {host} side {SIDES[i]} seed {seeds[k]} "
                  f"{RULES[j]} final population {int(result[-1, 0])}", flush=True)
    axes = {key: {"values": vals} for key, vals in {
        "side": SIDES, "arm": RULES, "seed": list(seeds), "round": np.arange(1, ROUNDS + 1)
    }.items()}
    meta = {k: {"dims": list(axes), "attrs": {"units": "residents" if k == "population"
                                             else "events per round"}} for k in FIELDS}
    write_h5_with_scales(path, arrays, axes, meta, {
        "host": host, "preset": "minimal", "overrides": {k: ARMS[k] for k in RULES},
        "python": sys.version, "numpy": np.__version__,
    })


def remote(host, block, workers, path):
    # Each dispatch has an isolated source tree. Never edit the host's working copy.
    ssh = ["ssh", "-o", "BatchMode=yes", host]
    remote_dir = subprocess.check_output(
        [*ssh, "mktemp -d ~/projects/leviathan/minimal.XXXXXXXX"], text=True
    ).strip()
    print(f"Remote workspace on {host} at {remote_dir}", flush=True)
    files = ["shared/name_list.txt", "scripts/explore/remote_runner.py",
             "scripts/explore/run_minimal.py", "scripts/explore/replicate_minimal.py"]
    for package in ("shared", "evolutionary"):
        files.extend(str(p.relative_to(ROOT)) for p in (ROOT / package).glob("*.py"))
    subprocess.run(["rsync", "-azR", *files, f"{host}:{remote_dir}/"], cwd=ROOT, check=True)
    cmd = (f"cd {shlex.quote(remote_dir)} && ../.venv/bin/python -u "
           f"scripts/explore/replicate_minimal.py --host {host} --block {block} --workers {workers} --local")
    subprocess.run([*ssh, cmd], check=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-az", f"{host}:{remote_dir}/{path.relative_to(ROOT)}", str(path)],
                   check=True)


def check(path, block):
    with h5py.File(path, "r") as f:
        for dim, expected in (("side", SIDES), ("seed", BLOCKS[block]), ("round", range(1, ROUNDS+1))):
            np.testing.assert_array_equal(f[f"axes/{dim}"][:], list(expected))
        np.testing.assert_array_equal(f["axes/arm"].asstr()[:], RULES)
        data = {key: f["results"][key][:] for key in FIELDS}
    for key, v in data.items():
        if not np.all(np.isfinite(v) & (v >= 0)):
            raise ValueError(f"Invalid values for {key}")
    pop = data["population"]
    initial = (np.array(SIDES)[:, None, None, None] // 4) ** 2
    np.testing.assert_array_equal(pop, initial + (data["births"]-data["deaths"]).cumsum(axis=-1))
    changed = data["changed_permissions"]
    if changed[:, :-1].any() or (changed % 2).any():
        raise ValueError("Unexpected changes in permit counts")
    metrics = {"trials": float(pop[..., -1].size), "changed_permissions": float(changed.sum())}
    for i, side in enumerate(SIDES):
        for j, rule in enumerate(RULES):
            metrics[f"survival_{side}_{rule}"] = float((pop[i, j, :, -1] >= 3).mean())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=BLOCKS, required=True)
    parser.add_argument("--block", choices=BLOCKS, help="Original seed block, for rerouting a failed host")
    parser.add_argument("--local", action="store_true", help="Run this block on the current machine")
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    block = args.block or args.host
    path = OUT / f"replication_{block.lower()}.h5"
    if path.exists() or args.workers < 1:
        parser.error("Choose positive workers and a block without an existing result.")
    if args.local:
        compute(args.host, block, args.workers, path)
    else:
        remote(args.host, block, args.workers, path)
    metrics = check(path, block)
    print(f"Data: {path.relative_to(ROOT)}", flush=True)
    if not args.local:
        print("METRICS_JSON: " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
