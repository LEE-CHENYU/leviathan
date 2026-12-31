#!/usr/bin/env python3
"""Q-02 Companion Check: Properly normalized true tag parochialism Delta_Pi = Pi_vis - Pi_blind.

Uses exact bounded interaction-rate difference over all candidate interaction pairs
(clear + self_blocked + neighbor_blocked) recorded BEFORE fight/trade in each round,
eliminating post-death denominator shrinkage. Runs on Haku (20 workers) in ~30 seconds.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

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


def _worker_pi(task: Tuple[int, int, int, float, bool]) -> Tuple[int, int, int, Dict[str, float]]:
    ai, vi, si, alpha, vis = task
    cfg = SimulationConfig.preset(
        "modern",
        land_shape=(28, 28),
        init_member_num=49,
        random_seed=45000 + ai * 100 + si,  # Paired seeds across color_visible
        parameter_influence=float(alpha),
        color_adopt_prob=0.50,
        color_visible=bool(vis),
        fresh_schism_color=True,
        free_genome_bounds=False,
        learning_mode="none",
    )
    eng = Engine(config=cfg)
    isl = eng.island

    off_s = off_d = atk_s = atk_d = 0
    cand_s = cand_d = 0

    for r in range(1, 251):
        if isl.current_member_num <= 2:
            break
        eng.step()
        if r < 50:
            continue

        # Count exact unique candidate neighbor pairs across all 3 neighbor lists
        id_map = {m.id: int(m.coalition_id) for m in isl.all_members}
        for m in isl.current_members:
            c1 = int(m.coalition_id)
            seen = set()
            for nb in m.current_clear_list:
                seen.add(nb)
            for nb in m.current_self_blocked_list:
                seen.add(nb)
            for _, nb in m.current_neighbor_blocked_list:
                seen.add(nb)
            for nb in seen:
                if nb != m.id and nb in id_map:
                    if id_map[nb] == c1:
                        cand_s += 1
                    else:
                        cand_d += 1

        for ev in isl.last_round_events:
            et = ev.get("type")
            sc = bool(ev.get("same_color", False))
            if et == "offer":
                if sc:
                    off_s += 1
                else:
                    off_d += 1
            elif et == "attack":
                if sc:
                    atk_s += 1
                else:
                    atk_d += 1

    # Excess in-group offer bias & out-group attack bias relative to candidate pair composition
    tot_cand = cand_s + cand_d
    tot_off = off_s + off_d
    tot_atk = atk_s + atk_d
    if tot_cand >= 50 and tot_off >= 10 and tot_atk >= 10:
        f_same = cand_s / float(tot_cand)
        f_diff = cand_d / float(tot_cand)
        # Offer favoritism = observed same-color offer share minus chance (same-color neighbor share)
        off_bias = (off_s / float(tot_off)) - f_same
        # Attack out-group bias = observed diff-color attack share minus chance (diff-color neighbor share)
        atk_bias = (atk_d / float(tot_atk)) - f_diff
        pi_excess = float(off_bias + atk_bias)
    else:
        off_bias = atk_bias = pi_excess = np.nan

    return ai, vi, si, {
        "survived": 1.0 if isl.current_member_num > 2 and isl.current_round >= 250 else 0.0,
        "off_bias": off_bias,
        "atk_bias": atk_bias,
        "pi_excess": pi_excess,
    }


def run_local(workers: int, out_h5: Path) -> None:
    t0 = time.perf_counter()
    alphas = [0.00, 0.03, 0.15, 0.60, 1.00]
    vis_flags = [True, False]
    seeds = 12
    tasks = [
        (ai, vi, si, a, v)
        for ai, a in enumerate(alphas)
        for vi, v in enumerate(vis_flags)
        for si in range(seeds)
    ]
    print(f"[1/1] Q-02 exact parochialism control ({len(tasks)} runs, L=28, 250r, {workers} workers)", flush=True)
    keys = ["survived", "off_bias", "atk_bias", "pi_excess"]
    arrs = {k: np.full((len(alphas), 2, seeds), np.nan, dtype=np.float64) for k in keys}
    with mp.get_context("spawn").Pool(processes=workers) as pool:
        for ai, vi, si, out in pool.imap_unordered(_worker_pi, tasks):
            for k in keys:
                arrs[k][ai, vi, si] = out[k]

    axes = {
        "alpha": {"values": np.array(alphas, dtype=np.float64), "label": "parameter_influence"},
        "color_visible": {"values": np.array([1, 0], dtype=np.int32), "label": "color_visible"},
        "seed": {"values": np.arange(seeds, dtype=np.int32), "label": "seed"},
    }
    ds_meta = {k: {"dims": ["alpha", "color_visible", "seed"]} for k in keys}
    write_h5_with_scales(out_h5, arrs, axes, ds_meta, attrs={"study": "Q-02 Exact Parochialism Control"})

    pi_v = float(np.nanmean(arrs["pi_excess"][:, 0, :]))
    pi_b = float(np.nanmean(arrs["pi_excess"][:, 1, :]))
    off_v = float(np.nanmean(arrs["off_bias"][:, 0, :]))
    off_b = float(np.nanmean(arrs["off_bias"][:, 1, :]))
    atk_v = float(np.nanmean(arrs["atk_bias"][:, 0, :]))
    atk_b = float(np.nanmean(arrs["atk_bias"][:, 1, :]))
    print(
        f"METRICS_JSON: {json.dumps({'pi_excess_vis': pi_v, 'pi_excess_blind': pi_b, 'delta_pi_excess': pi_v - pi_b, 'off_bias_vis': off_v, 'off_bias_blind': off_b, 'atk_bias_vis': atk_v, 'atk_bias_blind': atk_b, 'runtime_seconds': round(time.perf_counter()-t0, 2)})}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="Haku")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--out", default="runs/wave1_q01_q04/q02_parochialism_control.h5")
    args = parser.parse_args()
    if args.local:
        run_local(args.workers, REPO_ROOT / args.out)
        return 0
    return run_remote_and_pull(
        host=args.host,
        script_rel="scripts/explore/q02_parochialism_check.py",
        remote_args=["--workers", str(args.workers), "--out", args.out],
        output_rel_paths=[args.out],
    )


if __name__ == "__main__":
    raise SystemExit(main())
