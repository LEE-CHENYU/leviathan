#!/usr/bin/env python3
"""Supplementary action-rate diagnostic for Q-04 (fixes post-step round_action_dict clearing).

Measures actual per-capita birth, gift, raid, clear rates and raid-to-gift ratio directly
from `member.last_round_actions` (populated inside `new_round()` before returning) across
rounds 15..120 on L=31 (alpha=0.00, lr=0.05, 10 paired seeds x 7 conditions = 70 runs).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.explore.remote_runner import (
    run_remote_and_pull,
    set_single_thread_blas,
    write_h5_with_scales,
)

set_single_thread_blas()

from evolutionary.config import SimulationConfig
from evolutionary.engine import Engine


CONDITIONS = [
    ("none", "myopic"),
    ("baldwin", "myopic"),
    ("baldwin", "kin_inclusive"),
    ("baldwin", "multi_round"),
    ("lamarckian", "myopic"),
    ("lamarckian", "kin_inclusive"),
    ("lamarckian", "multi_round"),
]


def _worker(task: Tuple[int, int, str, str, int]) -> Tuple[int, int, Dict[str, float]]:
    ci, si, mode, rmode, rounds = task
    L = 31
    N0 = (L // 4) ** 2
    seed = 70000 + L * 100 + si  # Same seeds as Stage 4A alpha=0.00!
    cfg = SimulationConfig.preset(
        "modern",
        land_shape=(L, L),
        init_member_num=N0,
        random_seed=seed,
        free_genome_bounds=True,
        learning_mode=mode,
        learning_heuristics=False,
        learning_reward_mode=rmode,
        learning_rate=0.05,
        parameter_influence=0.0,
    )
    eng = Engine(config=cfg)
    isl = eng.island

    tot_pop = 0.0
    tot_offer = 0.0
    tot_attack = 0.0
    tot_repro = 0.0
    tot_clear = 0.0

    for r in range(1, rounds + 1):
        if isl.current_member_num <= 2:
            break
        eng.step()
        if r >= 15 and isl.current_member_num > 2:
            tot_pop += isl.current_member_num
            for m in isl.current_members:
                la = m.last_round_actions
                tot_offer += float(la.get("offer", 0))
                tot_attack += float(la.get("attack", 0))
                tot_repro += float(la.get("reproduce", 0))
                tot_clear += float(la.get("clear", 0))

    survived_120 = 1.0 if isl.current_member_num > 2 and isl.current_round >= rounds else 0.0
    denom = max(1.0, tot_pop)
    return ci, si, {
        "survived_120": survived_120,
        "end_round": float(isl.current_round),
        "end_pop": float(isl.current_member_num),
        "offer_per_cap": float(tot_offer / denom) if tot_pop > 0 else np.nan,
        "attack_per_cap": float(tot_attack / denom) if tot_pop > 0 else np.nan,
        "repro_per_cap": float(tot_repro / denom) if tot_pop > 0 else np.nan,
        "clear_per_cap": float(tot_clear / denom) if tot_pop > 0 else np.nan,
        "raid_to_gift": float(tot_attack / max(1.0, tot_offer)) if tot_pop > 0 else np.nan,
    }


def run_local(workers: int, out_h5: Path) -> None:
    t0 = time.perf_counter()
    seeds = 10
    rounds = 120
    keys = [
        "survived_120", "end_round", "end_pop",
        "offer_per_cap", "attack_per_cap", "repro_per_cap",
        "clear_per_cap", "raid_to_gift",
    ]
    arrs = {k: np.full((len(CONDITIONS), seeds), np.nan, dtype=np.float64) for k in keys}
    tasks = [
        (ci, si, mode, rmode, rounds)
        for ci, (mode, rmode) in enumerate(CONDITIONS)
        for si in range(seeds)
    ]
    print(f"[1/1] Q-04 action-rate diagnostic ({len(tasks)} runs, L=31, a=0.00, 120r)", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        for ci, si, out in pool.imap_unordered(_worker, tasks):
            for k in keys:
                arrs[k][ci, si] = out[k]

    axes = {
        "condition": {"values": np.array([f"{m}/{r}" for m, r in CONDITIONS]), "label": "mode/reward"},
        "seed": {"values": np.arange(seeds, dtype=np.int32), "label": "seed"},
    }
    ds_meta = {k: {"dims": ["condition", "seed"]} for k in keys}
    write_h5_with_scales(
        out_h5,
        arrs,
        axes,
        ds_meta,
        attrs={
            "study": "Q-04 Action-Rate Diagnostic (last_round_actions)",
            "premise": "A-02",
            "rounds": rounds,
            "runtime_seconds": round(time.perf_counter() - t0, 2),
        },
    )
    metrics = {
        "repro_none": float(np.nanmean(arrs["repro_per_cap"][0])),
        "repro_baldwin_myopic": float(np.nanmean(arrs["repro_per_cap"][1])),
        "repro_baldwin_kin": float(np.nanmean(arrs["repro_per_cap"][2])),
        "repro_lamarck_myopic": float(np.nanmean(arrs["repro_per_cap"][4])),
        "repro_lamarck_kin": float(np.nanmean(arrs["repro_per_cap"][5])),
        "offer_none": float(np.nanmean(arrs["offer_per_cap"][0])),
        "offer_baldwin_myopic": float(np.nanmean(arrs["offer_per_cap"][1])),
        "attack_none": float(np.nanmean(arrs["attack_per_cap"][0])),
        "attack_baldwin_myopic": float(np.nanmean(arrs["attack_per_cap"][1])),
        "runtime_seconds": float(round(time.perf_counter() - t0, 2)),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="Haku")
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--out", default="runs/wave1_q01_q04/q04_action_rates.h5")
    args = parser.parse_args()
    if args.local:
        run_local(args.workers, REPO_ROOT / args.out)
        return 0
    return run_remote_and_pull(
        host=args.host,
        script_rel="scripts/explore/run_q04_action_check.py",
        remote_args=["--workers", str(args.workers), "--out", args.out],
        output_rel_paths=[args.out],
    )


if __name__ == "__main__":
    raise SystemExit(main())
