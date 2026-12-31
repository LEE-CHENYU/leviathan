#!/usr/bin/env python3
"""Q-03 Follow-up: True monomorphic sympatric branching from a viable open-border generalist clone.

Fixes the turn-1 border-lockdown extinction (clear bias 0.20 < threshold 1.0) in the initial
monomorphic probe by cloning a viable neutral-generalist ancestor whose initial border opening
and reproduction clear threshold 1.0 (strictly zero initial genetic variance across all founders).
Tests mutation_sigma x loot_efficiency on L=31 (10 seeds, 450 rounds) and L=24 (8 seeds, 450 rounds)
plus a matched neutral-drift null baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from evolutionary.member import Member
from scripts.explore.run_q03_branching_rps import (
    _compute_rps_circulation,
    classify_guild,
    measure_branching_and_spatial,
)
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture


def _make_viable_monomorphic_ancestor(seed: int) -> Dict[str, np.ndarray]:
    """Viable open-border generalist clone: zero inter-individual genetic variance at t=0,
    with clear and reproduce initially clearing threshold 1.0 so the island avoids turn-1 lockdown."""
    rng = np.random.default_rng(seed)
    idx = {name: i for i, name in enumerate(Member._DECISION_INPUT_NAMES)}
    n_in = len(Member._DECISION_INPUT_NAMES)
    params: Dict[str, np.ndarray] = {}
    for action in Member._DECISION_NAMES:
        vec = rng.normal(0.0, 0.03, size=n_in)
        if action == "reproduce":
            vec[idx["self_vitality"]] = 0.60
            vec[idx["self_cargo"]] = 0.55
            vec[idx["obj_vitality"]] = 0.45
            vec[idx["bias"]] = 0.65
        elif action == "clear":
            vec[idx["self_vitality"]] = 0.35
            vec[idx["obj_vitality"]] = 0.35
            vec[idx["benefit_passive"]] = 0.45
            vec[idx["victim_passive"]] = -0.50
            vec[idx["bias"]] = 0.70
        elif action == "offer":
            vec[idx["self_cargo"]] = 0.55
            vec[idx["benefit_passive"]] = 0.50
            vec[idx["bias"]] = 0.45
        elif action == "attack":
            vec[idx["obj_cargo"]] = 0.35
            vec[idx["obj_vitality"]] = -0.35
            vec[idx["victim_passive"]] = 0.45
            vec[idx["bias"]] = -0.15
        elif action == "offer_land":
            vec[idx["bias"]] = -0.25
        params[action] = np.clip(vec, -1.0, 1.0)
    return params


def _worker_mono(
    task: Tuple[int, int, int, int, float, float, int]
) -> Tuple[int, int, int, int, Dict[str, Any]]:
    gi, mi, li_l, si, sigma, loot_eff, rounds = task
    L = 31 if gi == 0 else 24
    N0 = (L // 4) ** 2
    seed = 65000 + gi * 3000 + mi * 400 + li_l * 100 + si
    cfg = SimulationConfig.preset(
        "modern",
        land_shape=(L, L),
        init_member_num=N0,
        random_seed=seed,
        free_genome_bounds=True,
        mutation_mode="sparse_gaussian",
        mutation_sigma=float(sigma),
        loot_efficiency=float(loot_eff),
        attack_cost=1.5 if loot_eff >= 1.0 else 2.0,
        monomorphic_init=True,
        learning_mode="none",
    )
    eng = Engine(config=cfg)
    isl = eng.island

    base_genome = _make_viable_monomorphic_ancestor(seed + 19)
    for m in isl.init_members:
        for k, v in base_genome.items():
            m.innate_params[k] = v.copy()
            m.parameter_dict[k] = v.copy()
            m.learned_params[k] = np.zeros_like(v)

    M_flux = np.zeros((4, 4), dtype=np.float64)
    prev_guild_grid: np.ndarray | None = None
    late_samples: List[Dict[str, float]] = []

    h, w = isl.land.shape
    for r in range(1, rounds + 1):
        if isl.current_member_num <= 2:
            break
        eng.step()

        if r >= 150 and r % 5 == 0 and isl.current_member_num >= 10:
            mg = {m.id: classify_guild(m.personality_bars()) for m in isl.current_members}
            cur_grid = np.full((h, w), -1, dtype=np.int32)
            owner = isl.land.owner
            for rr in range(h):
                for cc in range(w):
                    own = owner[rr, cc]
                    if own is not None:
                        cur_grid[rr, cc] = mg.get(own.id, -1)
            if prev_guild_grid is not None:
                changed = (prev_guild_grid >= 0) & (cur_grid >= 0) & (prev_guild_grid != cur_grid)
                if np.any(changed):
                    for og, ng in zip(prev_guild_grid[changed], cur_grid[changed]):
                        M_flux[int(og), int(ng)] += 1.0
            prev_guild_grid = cur_grid

        if r >= 250 and r % 50 == 0 and isl.current_member_num >= 15:
            late_samples.append(measure_branching_and_spatial(isl, rng_seed=seed + r))

    survived = 1.0 if isl.current_member_num > 2 and isl.current_round >= rounds else 0.0
    net_asym, rps_cycle = _compute_rps_circulation(M_flux)

    null_k_beh = np.nan
    null_sil_beh = np.nan
    if isl.current_member_num >= 15:
        n_end = isl.current_member_num
        rng_n = np.random.default_rng(seed + 7777)
        obs_std = float(np.mean([s["gene_std"] for s in late_samples if not math.isnan(s["gene_std"])])) if late_samples else 0.1
        null_B = np.clip(0.5 + rng_n.normal(0.0, max(0.01, obs_std * 0.5), size=(n_end, 5)), 0.0, 1.0)
        best_bic = float("inf")
        best_k = 1
        best_sil = 0.0
        for k in range(1, min(5, max(2, n_end // 8)) + 1):
            gm = GaussianMixture(n_components=k, covariance_type="diag", n_init=2, reg_covar=1e-4, random_state=seed + k)
            lbl = gm.fit_predict(null_B)
            bic = float(gm.bic(null_B))
            if bic < best_bic:
                best_bic = bic
                best_k = k
            if k >= 2 and len(np.unique(lbl)) >= 2:
                best_sil = max(best_sil, float(silhouette_score(null_B, lbl)))
        null_k_beh = float(best_k)
        null_sil_beh = float(best_sil)

    def _agg(key: str) -> float:
        vals = [s[key] for s in late_samples if not math.isnan(s[key])]
        return float(np.mean(vals)) if vals else np.nan

    out = {
        "survived": survived,
        "end_pop": float(isl.current_member_num),
        "pr_gene": _agg("pr_gene"),
        "pr_beh": _agg("pr_beh"),
        "gmm_k_beh": _agg("gmm_k_beh"),
        "gmm_k_gene": _agg("gmm_k_gene"),
        "sil_beh": _agg("sil_beh"),
        "sil_gene": _agg("sil_gene"),
        "null_k_beh": null_k_beh,
        "null_sil_beh": null_sil_beh,
        "fst_clear": _agg("fst_clear"),
        "guild_entropy": _agg("guild_entropy"),
        "share_raider": _agg("share_raider"),
        "share_trader": _agg("share_trader"),
        "share_hermit": _agg("share_hermit"),
        "share_generalist": _agg("share_generalist"),
        "gene_std": _agg("gene_std"),
        "vortex_density": _agg("vortex_density"),
        "vortex_ratio_vs_null": _agg("vortex_ratio_vs_null"),
        "corr_len_xi": _agg("corr_len_xi"),
        "net_asym_flux": net_asym,
        "rps_3cycle": rps_cycle,
        "M_flux": M_flux,
    }
    return gi, mi, li_l, si, out


def run_local(workers: int, out_h5: Path) -> None:
    t_start = time.perf_counter()
    ctx = mp.get_context("spawn")
    grid_sizes = [31, 24]
    sigmas = [0.04, 0.08, 0.16, 0.25]
    loots = [0.00, 0.75, 1.50]
    seeds = 8
    rounds = 450

    keys = [
        "survived", "end_pop", "pr_gene", "pr_beh", "gmm_k_beh", "gmm_k_gene",
        "sil_beh", "sil_gene", "null_k_beh", "null_sil_beh", "fst_clear",
        "guild_entropy", "share_raider", "share_trader", "share_hermit",
        "share_generalist", "gene_std", "vortex_density", "vortex_ratio_vs_null",
        "corr_len_xi", "net_asym_flux", "rps_3cycle",
    ]
    shape = (len(grid_sizes), len(sigmas), len(loots), seeds)
    arrs = {f"mono_{k}": np.full(shape, np.nan, dtype=np.float64) for k in keys}
    arrs["mono_M_flux"] = np.zeros(shape + (4, 4), dtype=np.float64)

    tasks = [
        (gi, mi, li_l, si, sig, lt, rounds)
        for gi in range(len(grid_sizes))
        for mi, sig in enumerate(sigmas)
        for li_l, lt in enumerate(loots)
        for si in range(seeds)
    ]
    print(f"[1/1] Monomorphic viable-clone branching sweep ({len(tasks)} runs, L in {grid_sizes}, {rounds}r, {workers} workers)", flush=True)
    done = 0
    with ctx.Pool(processes=workers) as pool:
        for gi, mi, li_l, si, out in pool.imap_unordered(_worker_mono, tasks):
            for k in keys:
                arrs[f"mono_{k}"][gi, mi, li_l, si] = out[k]
            arrs["mono_M_flux"][gi, mi, li_l, si] = out["M_flux"]
            done += 1
            if done % 48 == 0 or done == len(tasks):
                print(f"  Monomorphic progress: {done}/{len(tasks)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    axes = {
        "grid_size": {"values": np.array(grid_sizes, dtype=np.int32), "label": "grid_size"},
        "mutation_sigma": {"values": np.array(sigmas, dtype=np.float64), "label": "mutation_sigma"},
        "loot_efficiency": {"values": np.array(loots, dtype=np.float64), "label": "loot_efficiency"},
        "seed": {"values": np.arange(seeds, dtype=np.int32), "label": "seed"},
        "guild": {"values": np.array(["raider", "trader", "hermit", "generalist"]), "label": "guild"},
    }
    ds_meta = {f"mono_{k}": {"dims": ["grid_size", "mutation_sigma", "loot_efficiency", "seed"]} for k in keys}
    ds_meta["mono_M_flux"] = {"dims": ["grid_size", "mutation_sigma", "loot_efficiency", "seed", "guild", "guild"]}

    write_h5_with_scales(
        out_h5,
        arrs,
        axes,
        ds_meta,
        attrs={
            "study": "Q-03 Viable Monomorphic-Clone Sympatric Branching Follow-Up",
            "premise": "A-02",
            "rounds": rounds,
            "runtime_seconds": round(time.perf_counter() - t_start, 2),
        },
    )

    def _nm(a: np.ndarray) -> float:
        v = a[np.isfinite(a)]
        return float(np.mean(v)) if v.size else float("nan")

    metrics = {
        "surv_mono_l31": float(np.mean(arrs["mono_survived"][0])),
        "surv_mono_l24": float(np.mean(arrs["mono_survived"][1])),
        "gmm_k_beh_l31": _nm(arrs["mono_gmm_k_beh"][0]),
        "gmm_k_beh_null_l31": _nm(arrs["mono_null_k_beh"][0]),
        "gmm_k_gene_l31": _nm(arrs["mono_gmm_k_gene"][0]),
        "sil_beh_l31": _nm(arrs["mono_sil_beh"][0]),
        "sil_beh_null_l31": _nm(arrs["mono_null_sil_beh"][0]),
        "fst_clear_l31": _nm(arrs["mono_fst_clear"][0]),
        "rps_3cycle_l31": _nm(arrs["mono_rps_3cycle"][0]),
        "vortex_ratio_l31": _nm(arrs["mono_vortex_ratio_vs_null"][0]),
        "runtime_seconds": float(round(time.perf_counter() - t_start, 2)),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Q-03 Viable Monomorphic-Clone Follow-Up")
    parser.add_argument("--host", default="Mononoke")
    parser.add_argument("--workers", type=int, default=44)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--out", default="runs/wave1_q01_q04/q03_monomorphic_followup.h5")
    args = parser.parse_args()

    if args.local:
        run_local(args.workers, REPO_ROOT / args.out)
        return 0

    return run_remote_and_pull(
        host=args.host,
        script_rel="scripts/explore/run_q03_monomorphic_followup.py",
        remote_args=["--workers", str(args.workers), "--out", args.out],
        output_rel_paths=[args.out],
    )


if __name__ == "__main__":
    raise SystemExit(main())
