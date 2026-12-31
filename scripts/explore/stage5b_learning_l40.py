#!/usr/bin/env python3
"""Tracked L=24 & L=40 forensic probe isolating the myopic parental-cost trap in clean learning (F-11)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evolutionary.config import SimulationConfig
from evolutionary.engine import Engine
from evolutionary.member import Member
from scripts.explore.foundational_v2_sweeps import OUT_DIR, save_h5_with_scales


def _run_one(args: Tuple[int, int, str, int]) -> Tuple[Tuple[int, str, int], Dict[str, Any]]:
    L, N, mode, sd = args
    cfg = SimulationConfig.preset(
        "modern",
        land_shape=(L, L),
        init_member_num=N,
        rounds=200,
        random_seed=sd,
        learning_mode=mode,
        learning_heuristics=False,
    )
    eng = Engine(config=cfg)
    isl = eng.island
    n_act = len(Member._DECISION_NAMES)
    r40_sl2 = np.full(n_act, np.nan, dtype=np.float64)
    r120_sl2 = np.full(n_act, np.nan, dtype=np.float64)
    tot_births = 0

    for r in range(1, 201):
        if isl.current_member_num <= 1:
            break
        s = eng.step()
        tot_births += int(s["births"])
        if r in (40, 120) and isl.current_members:
            target = r40_sl2 if r == 40 else r120_sl2
            for ai, a in enumerate(Member._DECISION_NAMES):
                mv = np.mean([m.learned_params[a] for m in isl.current_members], axis=0)
                target[ai] = float(np.sign(np.mean(mv)) * np.linalg.norm(mv))

    surv = float(len(eng.history) == 200 and isl.current_member_num > 1)
    return (L, mode, sd), {
        "survived": surv,
        "end_round": float(len(eng.history)),
        "end_pop": float(isl.current_member_num),
        "tot_births": float(tot_births),
        "r40_sl2": r40_sl2,
        "r120_sl2": r120_sl2,
    }


def main() -> None:
    sizes = [(24, 36), (40, 100)]
    modes = ("none", "baldwin", "lamarckian")
    seeds = list(range(700, 708))
    tasks = [(L, N, mode, sd) for L, N in sizes for mode in modes for sd in seeds]
    print(f"[1/1] stage5b_learning_l40 ({len(tasks)} runs: L=24,40 x 3 clean modes x 8 seeds)", flush=True)

    res: Dict[Tuple[int, str, int], Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            k, v = fut.result()
            res[k] = v
            done += 1
            if done == len(tasks) or done % 12 == 0:
                print(f"  [{done}/{len(tasks)}] stage5b_learning_l40", flush=True)

    n_sz, n_m, n_s, n_a = len(sizes), len(modes), len(seeds), len(Member._DECISION_NAMES)
    arrays: Dict[str, np.ndarray] = {}
    dmeta: Dict[str, Dict[str, Any]] = {}
    for k in ("survived", "end_round", "end_pop", "tot_births"):
        arr = np.zeros((n_sz, n_m, n_s), dtype=np.float64)
        for zi, (L, _) in enumerate(sizes):
            for mi, mode in enumerate(modes):
                for si, sd in enumerate(seeds):
                    arr[zi, mi, si] = res[(L, mode, sd)][k]
        arrays[f"probe/{k}"] = arr
        dmeta[f"probe/{k}"] = {"axes": ["grid_size", "mode_idx", "seed_8"]}

    for k in ("r40_sl2", "r120_sl2"):
        arr = np.full((n_sz, n_m, n_s, n_a), np.nan, dtype=np.float64)
        for zi, (L, _) in enumerate(sizes):
            for mi, mode in enumerate(modes):
                for si, sd in enumerate(seeds):
                    arr[zi, mi, si, :] = res[(L, mode, sd)][k]
        arrays[f"probe/{k}"] = arr
        dmeta[f"probe/{k}"] = {"axes": ["grid_size", "mode_idx", "seed_8", "action_idx"]}

    axes = {
        "grid_size": (np.array([24, 40], dtype=np.int32), {"units": "tiles_per_side"}),
        "mode_idx": (np.arange(n_m, dtype=np.int32), {"labels": list(modes)}),
        "seed_8": (np.array(seeds, dtype=np.int32), {}),
        "action_idx": (np.arange(n_a, dtype=np.int32), {"labels": list(Member._DECISION_NAMES)}),
    }
    h5_path = OUT_DIR / "stage5b_learning_l40.h5"
    save_h5_with_scales(h5_path, arrays, axes, dmeta, {"stage": "stage5b_v2", "rounds": 200})

    metrics = {
        "L40_none_survival": round(float(np.mean(arrays["probe/survived"][1, 0])), 4),
        "L40_baldwin_survival": round(float(np.mean(arrays["probe/survived"][1, 1])), 4),
        "L40_lamarckian_survival": round(float(np.mean(arrays["probe/survived"][1, 2])), 4),
        "L40_none_med_births": round(float(np.median(arrays["probe/tot_births"][1, 0])), 2),
        "L40_baldwin_med_births": round(float(np.median(arrays["probe/tot_births"][1, 1])), 2),
        "L40_lamarckian_med_births": round(float(np.median(arrays["probe/tot_births"][1, 2])), 2),
        "L40_r40_baldwin_offer_sl2": round(float(np.nanmean(arrays["probe/r40_sl2"][1, 1, :, 1])), 4),
        "L40_r40_baldwin_repro_sl2": round(float(np.nanmean(arrays["probe/r40_sl2"][1, 1, :, 2])), 4),
        "L40_r40_baldwin_clear_sl2": round(float(np.nanmean(arrays["probe/r40_sl2"][1, 1, :, 3])), 4),
        "L40_r120_lamarck_repro_sl2": round(float(np.nanmean(arrays["probe/r120_sl2"][1, 2, :, 2])), 4),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


if __name__ == "__main__":
    main()
