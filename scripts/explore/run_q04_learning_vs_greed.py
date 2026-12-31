#!/usr/bin/env python3
"""Q-04 Study: Within-lifetime learning (Baldwin vs Lamarckian vs selection), reward horizon, and Rogers' Paradox.

Runs four linked experiments building directly on F-11 and Q-02/BT-007 (all at L<=31 fast neighbor path):
  - Stage 4A (L=31, free_genome_bounds=True, 280 runs, 350r, 10 seeds): Full factorial
    learning_mode ({none, baldwin, lamarckian}) x learning_reward_mode ({myopic, kin_inclusive, multi_round})
    x parameter_influence ({0.00, 0.01, 0.03, 0.08}), measuring survival, welfare, raid-to-gift ratio,
    adult plasticity ||g_adult - g_birth|| (early vs late generations for Baldwin assimilation),
    innate cooperative score trajectory, and exact three-channel Price decomposition.
  - Stage 4B (L=31, free_genome_bounds=True, alpha=0.00, 300 runs, 350r, 10 seeds): Pure timescale ratio
    sweep (learning_rate in {0.005, 0.02, 0.05, 0.12, 0.25}) x learning_mode ({baldwin, lamarckian})
    x learning_reward_mode ({myopic, kin_inclusive, multi_round}), free of BT-007 horizontal dilution.
  - Stage 4C (L=31, free_genome_bounds=False, 168 runs, 350r, 8 seeds): Clean Rogers' Paradox test
    under sign-locked genome bounds (no BT-007 collapse) across learning_mode x learning_reward_mode
    x parameter_influence ({0.00, 0.05, 0.15}).
  - Stage 4D (L=24, free_genome_bounds=True, 84 runs, 350r, 6 seeds): Finite-size cross-check
    across learning_mode x learning_reward_mode at alpha in {0.00, 0.01}.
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


# ── Helpers for Baldwin Assimilation & Three-Channel Price Decomposition ─────


def _pop_gene_stats(island: Any) -> Dict[str, float]:
    """Compute adult plasticity ||learned||, innate cooperative scores, and mean generation."""
    members = island.current_members
    if not members:
        return {
            "plasticity_l2": np.nan,
            "plasticity_offer": np.nan,
            "plasticity_attack": np.nan,
            "plasticity_repro": np.nan,
            "innate_offer_mean": np.nan,
            "innate_attack_mean": np.nan,
            "innate_repro_mean": np.nan,
            "innate_coop_score": np.nan,
            "mean_gen": np.nan,
        }
    adults = [m for m in members if m.age >= 20] or members
    l2_all = []
    l_off = []
    l_atk = []
    l_rep = []
    in_off = []
    in_atk = []
    in_rep = []
    coop_scores = []
    gens = []

    for m in adults:
        lv = np.concatenate([m._ensure_parameter_length(k, source="learned") for k in Member._DECISION_NAMES])
        l2_all.append(float(np.linalg.norm(lv)))
        l_off.append(float(np.mean(m._ensure_parameter_length("offer", source="learned"))))
        l_atk.append(float(np.mean(m._ensure_parameter_length("attack", source="learned"))))
        l_rep.append(float(np.mean(m._ensure_parameter_length("reproduce", source="learned"))))

        io = m._ensure_parameter_length("offer", source="innate")
        ia = m._ensure_parameter_length("attack", source="innate")
        ir = m._ensure_parameter_length("reproduce", source="innate")
        in_off.append(float(np.mean(io)))
        in_atk.append(float(np.mean(ia)))
        in_rep.append(float(np.mean(ir)))
        # Innate cooperative score: innate offer bias + reciprocal benefit weight - innate attack bias
        coop_scores.append(float(io[-1] + io[16] - ia[-1]))
        gens.append(float(m.generation))

    return {
        "plasticity_l2": float(np.mean(l2_all)),
        "plasticity_offer": float(np.mean(l_off)),
        "plasticity_attack": float(np.mean(l_atk)),
        "plasticity_repro": float(np.mean(l_rep)),
        "innate_offer_mean": float(np.mean(in_off)),
        "innate_attack_mean": float(np.mean(in_atk)),
        "innate_repro_mean": float(np.mean(in_rep)),
        "innate_coop_score": float(np.mean(coop_scores)),
        "mean_gen": float(np.mean(gens)),
    }


def _mean_innate_and_learned_coop(island: Any) -> Tuple[float, float]:
    """Return scalar (mean innate coop index, mean learned coop index) across living members."""
    members = island.current_members
    if not members:
        return 0.0, 0.0
    in_c = []
    lr_c = []
    for m in members:
        io = m._ensure_parameter_length("offer", source="innate")
        ia = m._ensure_parameter_length("attack", source="innate")
        lo = m._ensure_parameter_length("offer", source="learned")
        la = m._ensure_parameter_length("attack", source="learned")
        in_c.append(float(io[-1] + io[16] - ia[-1]))
        lr_c.append(float(lo[-1] + lo[16] - la[-1]))
    return float(np.mean(in_c)), float(np.mean(lr_c))


def _step_with_price_decomp(island: Any) -> Tuple[float, float, float]:
    """Execute one full round matching `Island.step()` bit-for-bit, decomposing delta(coop_index) into:
    (delta_vertical_selection, delta_horizontal_cultural, delta_lifetime_learning).
    """
    isl = island
    cfg = isl.config
    in0, _ = _mean_innate_and_learned_coop(isl)

    isl._in_step = True
    try:
        isl.tile_churn *= np.float32(0.85)
        isl._round_decision_inputs.clear()
        isl._round_attack_pairs.clear()
        isl._round_synergy_volume.clear()
        isl._begin_round_ledger()

        delta_horiz = 0.0
        if isl.current_member_num > 0:
            isl.get_neighbors()
            isl.produce()
            isl.fight(prob_to_fight=cfg.prob_fight)
            isl.consume()

            in_pre_t, _ = _mean_innate_and_learned_coop(isl)
            isl.trade(prob_to_trade=cfg.prob_trade)
            in_post_t, _ = _mean_innate_and_learned_coop(isl)
            delta_horiz += (in_post_t - in_pre_t)

            if cfg.colonize:
                isl.colonize()

            in_pre_l, _ = _mean_innate_and_learned_coop(isl)
            isl.land_distribute(prob_to_distr=cfg.prob_land)
            in_post_l, _ = _mean_innate_and_learned_coop(isl)
            delta_horiz += (in_post_l - in_pre_l)

            isl.reproduce(prob_of_reproduce=cfg.prob_reproduce)

        _, lr_pre_learn = _mean_innate_and_learned_coop(isl)
        isl.new_round(save_file=False, log_status=False)
        in_post_learn, lr_post_learn = _mean_innate_and_learned_coop(isl)
    finally:
        isl._in_step = False

    delta_vert = (in_post_learn - in0) - delta_horiz
    delta_learn = lr_post_learn - lr_pre_learn
    return float(delta_vert), float(delta_horiz), float(delta_learn)


# ── Worker Function ──────────────────────────────────────────────────────────


def _run_one_q04(
    L: int,
    seed: int,
    mode: str,
    reward_mode: str,
    alpha: float,
    lr: float,
    rounds: int,
    free_bounds: bool = True,
) -> Dict[str, float]:
    N0 = (L // 4) ** 2
    cfg = SimulationConfig.preset(
        "modern",
        land_shape=(L, L),
        init_member_num=N0,
        random_seed=seed,
        free_genome_bounds=bool(free_bounds),
        learning_mode=mode,
        learning_heuristics=False,
        learning_reward_mode=reward_mode,
        learning_rate=float(lr),
        parameter_influence=float(alpha),
    )
    eng = Engine(config=cfg)
    isl = eng.island

    early_stats: List[Dict[str, float]] = []
    late_stats: List[Dict[str, float]] = []
    wealth_vals: List[float] = []
    tot_trades = 0.0
    tot_raids = 0.0
    tot_births = 0.0
    tot_pop_steps = 0.0
    price_v = 0.0
    price_h = 0.0
    price_l = 0.0
    price_n = 0

    for r in range(1, rounds + 1):
        if isl.current_member_num <= 2:
            break
        if 80 <= r <= rounds and r % 10 == 0:
            dv, dh, dl = _step_with_price_decomp(isl)
            price_v += dv
            price_h += dh
            price_l += dl
            price_n += 1
        else:
            eng.step()

        n_cur = isl.current_member_num
        if r >= 120 and n_cur > 2:
            tot_pop_steps += n_cur
            tot_trades += len(isl.round_action_dict.get("benefit", {}))
            tot_raids += len(isl.round_action_dict.get("attack", {}))
            tot_births += len(isl.round_action_dict.get("reproduce", {}))
            wealth_vals.append(float(np.mean([m.cargo + m.vitality for m in isl.current_members])))

        if r in (50, 75, 100) and n_cur > 2:
            early_stats.append(_pop_gene_stats(isl))
        if r in (250, 300, rounds) and n_cur > 2:
            late_stats.append(_pop_gene_stats(isl))

    survived = 1.0 if isl.current_member_num > 2 and isl.current_round >= rounds else 0.0

    def _agg(lst: List[Dict[str, float]], key: str) -> float:
        vals = [s[key] for s in lst if not math.isnan(s[key])]
        return float(np.mean(vals)) if vals else np.nan

    # Henrich demographic correlation: clear_list size vs wealth at end of run
    henrich_corr = np.nan
    if isl.current_member_num >= 10:
        ks = np.array([len(m.current_clear_list) for m in isl.current_members], dtype=np.float64)
        ws = np.array([m.cargo + m.vitality for m in isl.current_members], dtype=np.float64)
        if np.std(ks) > 1e-9 and np.std(ws) > 1e-9:
            henrich_corr = float(np.corrcoef(ks, ws)[0, 1])

    raid_to_gift = float(tot_raids / max(1.0, tot_trades)) if tot_pop_steps > 0 else np.nan
    early_plast = _agg(early_stats, "plasticity_l2")
    late_plast = _agg(late_stats, "plasticity_l2")
    early_coop = _agg(early_stats, "innate_coop_score")
    late_coop = _agg(late_stats, "innate_coop_score")

    # Baldwin assimilation indicator: late_plast - early_plast (<0 means shrinking drift)
    # paired with late_coop - early_coop (>0 means rising innate cooperation)
    return {
        "survived": survived,
        "end_round": float(isl.current_round),
        "end_pop": float(isl.current_member_num),
        "mean_wealth": float(np.mean(wealth_vals)) if wealth_vals else np.nan,
        "trade_per_cap": float(tot_trades / max(1.0, tot_pop_steps)) if tot_pop_steps > 0 else np.nan,
        "raid_per_cap": float(tot_raids / max(1.0, tot_pop_steps)) if tot_pop_steps > 0 else np.nan,
        "birth_per_cap": float(tot_births / max(1.0, tot_pop_steps)) if tot_pop_steps > 0 else np.nan,
        "raid_to_gift": raid_to_gift,
        "early_plasticity_l2": early_plast,
        "late_plasticity_l2": late_plast,
        "plasticity_offer": _agg(late_stats, "plasticity_offer"),
        "plasticity_attack": _agg(late_stats, "plasticity_attack"),
        "plasticity_repro": _agg(late_stats, "plasticity_repro"),
        "early_innate_coop": early_coop,
        "late_innate_coop": late_coop,
        "mean_gen": _agg(late_stats, "mean_gen"),
        "price_vert": float(price_v / max(1, price_n)) if price_n > 0 else np.nan,
        "price_horiz": float(price_h / max(1, price_n)) if price_n > 0 else np.nan,
        "price_learn": float(price_l / max(1, price_n)) if price_n > 0 else np.nan,
        "henrich_k_wealth_corr": henrich_corr,
    }


def _worker_4a(task: Tuple[int, int, int, int, int, str, str, float, int, bool]) -> Tuple[int, int, int, int, Dict[str, float]]:
    mi, ri, ai, si, L, mode, rmode, alpha, rounds, free_bounds = task
    seed = (70000 if free_bounds else 90000) + L * 100 + ai * 200 + si  # Paired seeds across learning_mode & reward_mode!
    return mi, ri, ai, si, _run_one_q04(L, seed, mode, rmode, alpha, 0.05, rounds, free_bounds=free_bounds)


def _worker_4b(task: Tuple[int, int, int, int, str, str, float, int]) -> Tuple[int, int, int, int, Dict[str, float]]:
    mi, ri, lri, si, mode, rmode, lr, rounds = task
    seed = 80000 + lri * 100 + si
    return mi, ri, lri, si, _run_one_q04(31, seed, mode, rmode, 0.00, lr, rounds, free_bounds=True)


# ── Main Sweep Runner ────────────────────────────────────────────────────────


def run_local(workers: int, out_h5: Path) -> None:
    t_start = time.perf_counter()
    ctx = mp.get_context("spawn")

    modes = ["none", "baldwin", "lamarckian"]
    rmodes = ["myopic", "kin_inclusive", "multi_round"]
    alphas = [0.00, 0.01, 0.03, 0.08]
    seeds_4a = 10
    rounds = 350

    keys = [
        "survived", "end_round", "end_pop", "mean_wealth", "trade_per_cap",
        "raid_per_cap", "birth_per_cap", "raid_to_gift", "early_plasticity_l2",
        "late_plasticity_l2", "plasticity_offer", "plasticity_attack",
        "plasticity_repro", "early_innate_coop", "late_innate_coop", "mean_gen",
        "price_vert", "price_horiz", "price_learn", "henrich_k_wealth_corr",
    ]

    # Stage 4A: L=31 factorial, free_genome_bounds=True (skip redundant reward_modes when mode == "none", mirror index 0)
    shape_4a = (len(modes), len(rmodes), len(alphas), seeds_4a)
    arrs_4a = {f"s4a_{k}": np.full(shape_4a, np.nan, dtype=np.float64) for k in keys}
    tasks_4a = [
        (mi, ri, ai, si, 31, mode, rmode, alpha, rounds, True)
        for mi, mode in enumerate(modes)
        for ri, rmode in enumerate(rmodes)
        if not (mode == "none" and ri > 0)
        for ai, alpha in enumerate(alphas)
        for si in range(seeds_4a)
    ]
    print(f"[1/4] Stage 4A-L31 (free bounds): mode x reward_mode x alpha ({len(tasks_4a)} runs, {rounds}r, {workers} workers)", flush=True)
    done = 0
    with ctx.Pool(processes=workers) as pool:
        for mi, ri, ai, si, out in pool.imap_unordered(_worker_4a, tasks_4a):
            for k in keys:
                arrs_4a[f"s4a_{k}"][mi, ri, ai, si] = out[k]
                if mi == 0 and ri == 0:
                    arrs_4a[f"s4a_{k}"][0, 1, ai, si] = out[k]
                    arrs_4a[f"s4a_{k}"][0, 2, ai, si] = out[k]
            done += 1
            if done % 50 == 0 or done == len(tasks_4a):
                print(f"  Stage 4A-L31 progress: {done}/{len(tasks_4a)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Stage 4B: Pure timescale ratio sweep (learning_rate) on L=31 at alpha=0.00 (no BT-007 dilution)
    modes_4b = ["baldwin", "lamarckian"]
    lrs = [0.005, 0.02, 0.05, 0.12, 0.25]
    seeds_4b = 10
    shape_4b = (len(modes_4b), len(rmodes), len(lrs), seeds_4b)
    arrs_4b = {f"s4b_{k}": np.full(shape_4b, np.nan, dtype=np.float64) for k in keys}
    tasks_4b = [
        (mi, ri, lri, si, mode, rmode, lr, rounds)
        for mi, mode in enumerate(modes_4b)
        for ri, rmode in enumerate(rmodes)
        for lri, lr in enumerate(lrs)
        for si in range(seeds_4b)
    ]
    print(f"[2/4] Stage 4B-L31 (alpha=0.00): learning_rate timescale sweep ({len(tasks_4b)} runs, {rounds}r)", flush=True)
    done = 0
    with ctx.Pool(processes=workers) as pool:
        for mi, ri, lri, si, out in pool.imap_unordered(_worker_4b, tasks_4b):
            for k in keys:
                arrs_4b[f"s4b_{k}"][mi, ri, lri, si] = out[k]
            done += 1
            if done % 60 == 0 or done == len(tasks_4b):
                print(f"  Stage 4B-L31 progress: {done}/{len(tasks_4b)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Stage 4C: Clean Rogers' Paradox test on L=31 under sign-locked bounds (free_genome_bounds=False)
    alphas_4c = [0.00, 0.05, 0.15]
    seeds_4c = 8
    shape_4c = (len(modes), len(rmodes), len(alphas_4c), seeds_4c)
    arrs_4c = {f"s4c_locked_{k}": np.full(shape_4c, np.nan, dtype=np.float64) for k in keys}
    tasks_4c = [
        (mi, ri, ai, si, 31, mode, rmode, alpha, rounds, False)
        for mi, mode in enumerate(modes)
        for ri, rmode in enumerate(rmodes)
        if not (mode == "none" and ri > 0)
        for ai, alpha in enumerate(alphas_4c)
        for si in range(seeds_4c)
    ]
    print(f"[3/4] Stage 4C-L31 (sign-locked bounds): Rogers' Paradox check ({len(tasks_4c)} runs, {rounds}r)", flush=True)
    done = 0
    with ctx.Pool(processes=workers) as pool:
        for mi, ri, ai, si, out in pool.imap_unordered(_worker_4a, tasks_4c):
            for k in keys:
                arrs_4c[f"s4c_locked_{k}"][mi, ri, ai, si] = out[k]
                if mi == 0 and ri == 0:
                    arrs_4c[f"s4c_locked_{k}"][0, 1, ai, si] = out[k]
                    arrs_4c[f"s4c_locked_{k}"][0, 2, ai, si] = out[k]
            done += 1
            if done % 40 == 0 or done == len(tasks_4c):
                print(f"  Stage 4C-L31 progress: {done}/{len(tasks_4c)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Stage 4D: Finite-size cross-check on L=24 (free_genome_bounds=True, alpha in {0.00, 0.01}, 6 seeds)
    alphas_4d = [0.00, 0.01]
    seeds_4d = 6
    shape_4d = (len(modes), len(rmodes), len(alphas_4d), seeds_4d)
    arrs_4d = {f"s4d_l24_{k}": np.full(shape_4d, np.nan, dtype=np.float64) for k in keys}
    tasks_4d = [
        (mi, ri, ai, si, 24, mode, rmode, alpha, rounds, True)
        for mi, mode in enumerate(modes)
        for ri, rmode in enumerate(rmodes)
        if not (mode == "none" and ri > 0)
        for ai, alpha in enumerate(alphas_4d)
        for si in range(seeds_4d)
    ]
    print(f"[4/4] Stage 4D-L24 (free bounds): finite-size check ({len(tasks_4d)} runs, {rounds}r)", flush=True)
    done = 0
    with ctx.Pool(processes=workers) as pool:
        for mi, ri, ai, si, out in pool.imap_unordered(_worker_4a, tasks_4d):
            for k in keys:
                arrs_4d[f"s4d_l24_{k}"][mi, ri, ai, si] = out[k]
                if mi == 0 and ri == 0:
                    arrs_4d[f"s4d_l24_{k}"][0, 1, ai, si] = out[k]
                    arrs_4d[f"s4d_l24_{k}"][0, 2, ai, si] = out[k]
            done += 1
            if done % 28 == 0 or done == len(tasks_4d):
                print(f"  Stage 4D-L24 progress: {done}/{len(tasks_4d)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    all_arrays: Dict[str, np.ndarray] = {}
    all_arrays.update(arrs_4a)
    all_arrays.update(arrs_4b)
    all_arrays.update(arrs_4c)
    all_arrays.update(arrs_4d)

    axes = {
        "learning_mode": {"values": np.array(modes), "label": "learning_mode"},
        "learning_mode_4b": {"values": np.array(modes_4b), "label": "learning_mode"},
        "reward_mode": {"values": np.array(rmodes), "label": "learning_reward_mode"},
        "alpha": {"values": np.array(alphas, dtype=np.float64), "label": "parameter_influence"},
        "alpha_4c": {"values": np.array(alphas_4c, dtype=np.float64), "label": "parameter_influence"},
        "alpha_4d": {"values": np.array(alphas_4d, dtype=np.float64), "label": "parameter_influence"},
        "learning_rate": {"values": np.array(lrs, dtype=np.float64), "label": "learning_rate"},
        "seed_4a": {"values": np.arange(seeds_4a, dtype=np.int32), "label": "seed"},
        "seed_4b": {"values": np.arange(seeds_4b, dtype=np.int32), "label": "seed"},
        "seed_4c": {"values": np.arange(seeds_4c, dtype=np.int32), "label": "seed"},
        "seed_4d": {"values": np.arange(seeds_4d, dtype=np.int32), "label": "seed"},
    }
    ds_meta: Dict[str, Dict[str, Any]] = {}
    for k in keys:
        ds_meta[f"s4a_{k}"] = {"dims": ["learning_mode", "reward_mode", "alpha", "seed_4a"]}
        ds_meta[f"s4b_{k}"] = {"dims": ["learning_mode_4b", "reward_mode", "learning_rate", "seed_4b"]}
        ds_meta[f"s4c_locked_{k}"] = {"dims": ["learning_mode", "reward_mode", "alpha_4c", "seed_4c"]}
        ds_meta[f"s4d_l24_{k}"] = {"dims": ["learning_mode", "reward_mode", "alpha_4d", "seed_4d"]}

    write_h5_with_scales(
        out_h5,
        all_arrays,
        axes,
        ds_meta,
        attrs={
            "study": "Q-04 Lifetime Learning: Baldwin Assimilation vs Myopic Greed",
            "premise": "A-02",
            "rounds": rounds,
            "runtime_seconds": round(time.perf_counter() - t_start, 2),
        },
    )

    def _nm(arr: np.ndarray) -> float:
        v = arr[np.isfinite(arr)]
        return float(np.mean(v)) if v.size else float("nan")

    metrics = {
        "surv_none_l31_free": float(np.mean(arrs_4a["s4a_survived"][0, 0])),
        "surv_baldwin_myopic_l31_free": float(np.mean(arrs_4a["s4a_survived"][1, 0])),
        "surv_baldwin_kin_l31_free": float(np.mean(arrs_4a["s4a_survived"][1, 1])),
        "surv_baldwin_multi_l31_free": float(np.mean(arrs_4a["s4a_survived"][1, 2])),
        "surv_lamarck_myopic_l31_free": float(np.mean(arrs_4a["s4a_survived"][2, 0])),
        "surv_lamarck_kin_l31_free": float(np.mean(arrs_4a["s4a_survived"][2, 1])),
        "surv_lamarck_multi_l31_free": float(np.mean(arrs_4a["s4a_survived"][2, 2])),
        "surv_none_l31_locked": float(np.mean(arrs_4c["s4c_locked_survived"][0, 0])),
        "surv_lamarck_kin_l31_locked": float(np.mean(arrs_4c["s4c_locked_survived"][2, 1])),
        "surv_lamarck_kin_l24_free": float(np.mean(arrs_4d["s4d_l24_survived"][2, 1])),
        "wealth_none_locked_a00": _nm(arrs_4c["s4c_locked_mean_wealth"][0, 0, 0, :]),
        "wealth_none_locked_a15": _nm(arrs_4c["s4c_locked_mean_wealth"][0, 0, 2, :]),
        "baldwin_kin_early_plast": _nm(arrs_4a["s4a_early_plasticity_l2"][1, 1]),
        "baldwin_kin_late_plast": _nm(arrs_4a["s4a_late_plasticity_l2"][1, 1]),
        "runtime_seconds": float(round(time.perf_counter() - t_start, 2)),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Q-04 Lifetime Learning & Rogers' Paradox Sweep")
    parser.add_argument("--host", default="Haku")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--out", default="runs/wave1_q01_q04/q04_learning_vs_greed.h5")
    args = parser.parse_args()

    if args.local:
        run_local(args.workers, REPO_ROOT / args.out)
        return 0

    return run_remote_and_pull(
        host=args.host,
        script_rel="scripts/explore/run_q04_learning_vs_greed.py",
        remote_args=["--workers", str(args.workers), "--out", args.out],
        output_rel_paths=[args.out],
    )


if __name__ == "__main__":
    raise SystemExit(main())
