#!/usr/bin/env python3
"""Foundational parameter exploration of Evolutionary Leviathan (Stages 1-6).

Runs multi-seed, multi-scale sweeps with rich forensic telemetry (mortality causes,
founder-vs-offspring relationship discontinuity, synergy inflation, RGB same_color
offset, clear percolation vs transitive closure, 5x23 genome selection, and compute
scaling) and exports HDF5 files with dimension scales plus METRICS_JSON summaries.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure repository root is importable when invoked via `lemmata track`
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evolutionary.config import SimulationConfig
from evolutionary.engine import Engine
from evolutionary.member import Member
import shared.island as shared_island_mod

OUT_DIR = REPO_ROOT / "runs" / "foundational"
LEMMATA_PYTHON = Path("/home/dychen/tools/lemmata/.venv/bin/python")
H5_EXPORT_SCRIPT = REPO_ROOT / "scripts" / "explore" / "h5_export.py"

CHECKPOINT_ROUNDS = (0, 5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 300, 400)
DEATH_CAUSES = ("starvation", "combat_killed", "upkeep_after_combat", "combat_recoil", "old_age")


def save_h5_with_scales(
    h5_path: Path,
    arrays: Dict[str, np.ndarray],
    axes: Dict[str, Tuple[np.ndarray, Dict[str, Any]]],
    dataset_meta: Dict[str, Dict[str, Any]],
    root_attrs: Dict[str, Any],
) -> None:
    """Write arrays + axes to a temporary .npz and convert into HDF5 with dimension scales."""
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = h5_path.with_suffix(".tmp.npz")
    tmp_meta = h5_path.with_suffix(".tmp.meta.json")
    payload = dict(arrays)
    meta_axes: Dict[str, Any] = {}
    for axis_name, (axis_vals, info) in axes.items():
        payload[f"axis__{axis_name}"] = np.asarray(axis_vals)
        meta_axes[axis_name] = info
    np.savez(tmp_npz, **payload)
    tmp_meta.write_text(
        json.dumps({"attrs": root_attrs, "axes": meta_axes, "datasets": dataset_meta}, indent=2),
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [str(LEMMATA_PYTHON), str(H5_EXPORT_SCRIPT), str(tmp_npz), str(tmp_meta), str(h5_path)],
            check=True,
        )
    finally:
        tmp_npz.unlink(missing_ok=True)
        tmp_meta.unlink(missing_ok=True)


def _direct_clear_and_pair_stats(island: Any) -> Dict[str, float]:
    """Compute direct physical-border clear rate, RGB stranger same_color offset, and rel stats."""
    members = island.current_members
    n = len(members)
    if n <= 1:
        return {
            "direct_clear_rate": 0.0,
            "stranger_same_color_mean": 0.0,
            "teammate_same_color_mean": 1.0,
            "rel_neg_frac": 0.0,
            "rel_zero_frac": 1.0,
            "rel_abs_tanh_mean": 0.0,
            "founder_frac": float(sum(1 for m in members if m.generation == 0) / max(1, n)),
            "max_nb_blocked": 0.0,
            "mean_clear_deg": 0.0,
        }

    # 1. Relationship matrix forensics (victim & benefit off-diagonal)
    rel_v = island.relationship_dict.get("victim")
    rel_b = island.relationship_dict.get("benefit")
    neg_cnt = 0
    zero_cnt = 0
    tot_entries = 0
    tanh_sum = 0.0
    for mat in (rel_v, rel_b):
        if mat is not None and mat.shape[0] == n:
            mask = ~np.eye(n, dtype=bool)
            vals = np.nan_to_num(mat[mask], nan=0.0)
            tot_entries += vals.size
            neg_cnt += int(np.sum(vals < -1e-9))
            zero_cnt += int(np.sum(np.abs(vals) <= 1e-9))
            tanh_sum += float(np.sum(np.abs(np.tanh(vals * 0.01))))
    rel_neg_frac = neg_cnt / max(1, tot_entries)
    rel_zero_frac = zero_cnt / max(1, tot_entries)
    rel_abs_tanh_mean = tanh_sum / max(1, tot_entries)

    # 2. Direct physical border clear rate & RGB same_color similarity for strangers
    living_by_id = {m.id: m for m in members}
    border_pairs = 0
    direct_cleared = 0
    for m in members:
        cset = set(m.current_clear_list)
        for nb_id in island.land.member_borders(m):
            if nb_id in living_by_id:
                border_pairs += 1
                if nb_id in cset:
                    direct_cleared += 1
    direct_clear_rate = direct_cleared / max(1, border_pairs)

    # 3. Sample stranger RGB same_color feature (v21)
    colors = np.array([m._current_color for m in members], dtype=float)
    cids = np.array([int(m.coalition_id) for m in members], dtype=int)
    diff = colors[:, None, :] - colors[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))
    sim = np.clip(1.0 - dists / 441.6729559, 0.0, 1.0)
    off = ~np.eye(n, dtype=bool)
    diff_team = off & (cids[:, None] != cids[None, :])
    same_team = off & (cids[:, None] == cids[None, :])
    stranger_sc = float(np.mean(sim[diff_team])) if np.any(diff_team) else 0.0
    teammate_sc = float(np.mean(sim[same_team])) if np.any(same_team) else 1.0

    founder_frac = sum(1 for m in members if m.generation == 0) / float(n)
    max_nb_blk = float(max(len(m.current_neighbor_blocked_list) for m in members))
    mean_clr_deg = float(np.mean([len(m.current_clear_list) for m in members]))

    return {
        "direct_clear_rate": float(direct_clear_rate),
        "stranger_same_color_mean": stranger_sc,
        "teammate_same_color_mean": teammate_sc,
        "rel_neg_frac": float(rel_neg_frac),
        "rel_zero_frac": float(rel_zero_frac),
        "rel_abs_tanh_mean": float(rel_abs_tanh_mean),
        "founder_frac": float(founder_frac),
        "max_nb_blocked": max_nb_blk,
        "mean_clear_deg": mean_clr_deg,
    }


def simulate_forensic(
    cfg_kwargs: Dict[str, Any],
    *,
    preset: Optional[str] = None,
    rounds: int = 250,
    record_genes: bool = False,
    count_rebuilds: bool = False,
    time_budget_s: float = 0.0,
) -> Dict[str, Any]:
    """Run one simulation with comprehensive forensic telemetry."""
    if preset is not None:
        cfg = SimulationConfig.preset(preset, rounds=rounds, **cfg_kwargs)
    else:
        cfg = SimulationConfig(rounds=rounds, **cfg_kwargs)

    rebuild_counter = [0]
    orig_builder = shared_island_mod._build_l1_hellinger_overlap_state
    if count_rebuilds:
        def _counted_builder(rel):
            rebuild_counter[0] += 1
            return orig_builder(rel)
        shared_island_mod._build_l1_hellinger_overlap_state = _counted_builder

    t0 = time.perf_counter()
    try:
        eng = Engine(config=cfg)
        isl = eng.island

        # Initial gene stats
        init_innate = None
        if record_genes and isl.current_members:
            init_innate = np.mean(
                [np.stack([m.innate_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
                axis=0,
            )

        # Round-0 relationship/color baseline
        r0_stats = _direct_clear_and_pair_stats(isl)

        checkpoints = [c for c in CHECKPOINT_ROUNDS if c <= rounds]
        cp_map = {c: idx for idx, c in enumerate(checkpoints)}
        n_cp = len(checkpoints)

        ts_pop = np.zeros(n_cp, dtype=np.float64)
        ts_vit = np.zeros(n_cp, dtype=np.float64)
        ts_cargo = np.zeros(n_cp, dtype=np.float64)
        ts_clr_d = np.zeros(n_cp, dtype=np.float64)
        ts_giant = np.zeros(n_cp, dtype=np.float64)
        ts_dom_c = np.zeros(n_cp, dtype=np.float64)
        ts_c_ent = np.zeros(n_cp, dtype=np.float64)
        ts_c_evn = np.zeros(n_cp, dtype=np.float64)
        ts_atk_r = np.zeros(n_cp, dtype=np.float64)
        ts_ben_r = np.zeros(n_cp, dtype=np.float64)
        ts_rel_neg = np.zeros(n_cp, dtype=np.float64)
        ts_rel_zero = np.zeros(n_cp, dtype=np.float64)
        ts_rel_tanh = np.zeros(n_cp, dtype=np.float64)
        ts_founder = np.zeros(n_cp, dtype=np.float64)
        ts_dir_clr = np.zeros(n_cp, dtype=np.float64)

        # Record r=0
        ts_pop[0] = float(isl.current_member_num)
        ts_vit[0] = float(np.mean([m.vitality for m in isl.current_members]))
        ts_cargo[0] = float(np.mean([m.cargo for m in isl.current_members]))
        ts_dom_c[0] = 1.0 / max(1, isl.current_member_num)
        ts_c_ent[0] = 1.0
        ts_c_evn[0] = 1.0
        ts_rel_neg[0] = r0_stats["rel_neg_frac"]
        ts_rel_zero[0] = r0_stats["rel_zero_frac"]
        ts_rel_tanh[0] = r0_stats["rel_abs_tanh_mean"]
        ts_founder[0] = 1.0

        # Cumulative economy & event forensics
        cum_harvest = 0.0
        cum_consumption = 0.0
        cum_synergy = 0.0
        cum_spoilage = 0.0
        cum_loot = 0.0
        cum_steal = 0.0
        cum_births = 0
        cum_deaths = 0
        cum_schisms = 0
        cum_color_changes = 0
        atk_same = 0
        atk_diff = 0
        off_same = 0
        off_diff = 0
        land_off_cnt = 0
        conquest_cnt = 0
        max_pop = isl.current_member_num
        max_nb_blocked = 0.0
        step_times: List[float] = []
        step_pops: List[int] = []
        step_rebuilds: List[int] = []
        timed_out = False

        # Steady-state window accumulators (last 50 rounds if reached, else last 20% of rounds)
        window_summaries: List[Dict[str, Any]] = []

        for r in range(1, rounds + 1):
            if isl.current_member_num <= 1:
                break
            if time_budget_s > 0.0 and (time.perf_counter() - t0) > time_budget_s:
                timed_out = True
                break

            rb_before = rebuild_counter[0]
            ts0 = time.perf_counter()
            summ = eng.step()
            dt_step = time.perf_counter() - ts0
            rb_delta = rebuild_counter[0] - rb_before

            step_times.append(dt_step)
            step_pops.append(int(summ["population"]))
            step_rebuilds.append(int(rb_delta))

            max_pop = max(max_pop, int(summ["population"]))
            cum_harvest += float(summ.get("production_total", 0.0))
            cum_consumption += float(summ.get("consumption_total", 0.0))
            cum_births += int(summ.get("births", 0))
            cum_deaths += int(summ.get("deaths", 0))
            cum_schisms += int(summ.get("schism_count", 0))

            for rec in isl.last_round_ledger:
                cum_spoilage += float(rec.get("spoiled", 0.0))
                cum_loot += float(rec.get("loot_gained", 0.0))
                cum_steal += float(rec.get("steal_lost", 0.0))

            for ev in isl.last_round_events:
                et = ev.get("type")
                if et == "offer":
                    cum_synergy += float(ev.get("synergy_bonus", 0.0))
                    if ev.get("same_color"):
                        off_same += 1
                    else:
                        off_diff += 1
                elif et == "attack":
                    if ev.get("same_color"):
                        atk_same += 1
                    else:
                        atk_diff += 1
                elif et == "offer_land":
                    land_off_cnt += 1
                elif et == "colonize" and ev.get("conquest"):
                    conquest_cnt += 1
                elif et == "color_change":
                    cum_color_changes += 1

            if isl.current_members:
                nb_b = max(len(m.current_neighbor_blocked_list) for m in isl.current_members)
                if nb_b > max_nb_blocked:
                    max_nb_blocked = float(nb_b)

            if r > rounds - 50:
                window_summaries.append(summ)

            if r in cp_map:
                idx = cp_map[r]
                st = _direct_clear_and_pair_stats(isl)
                ts_pop[idx] = float(summ["population"])
                ts_vit[idx] = float(summ["avg_vitality"])
                ts_cargo[idx] = float(summ["avg_cargo"])
                ts_clr_d[idx] = float(summ["clear_density"])
                ts_giant[idx] = float(summ["giant_clear_component_share"])
                ts_dom_c[idx] = float(summ["dominant_color_share"])
                ts_c_ent[idx] = float(summ["color_entropy"])
                ts_c_evn[idx] = float(summ["color_evenness"])
                ts_atk_r[idx] = float(summ["attack_rate"])
                ts_ben_r[idx] = float(summ["benefit_rate"])
                ts_rel_neg[idx] = st["rel_neg_frac"]
                ts_rel_zero[idx] = st["rel_zero_frac"]
                ts_rel_tanh[idx] = st["rel_abs_tanh_mean"]
                ts_founder[idx] = st["founder_frac"]
                ts_dir_clr[idx] = st["direct_clear_rate"]

        elapsed = time.perf_counter() - t0
        end_round = len(eng.history)
        survived = bool((not timed_out) and end_round == rounds and isl.current_member_num > 1)
        if timed_out and isl.current_member_num > 1:
            survived = True

        # Fill remaining checkpoints after extinction with final state
        last_cp_filled = 0
        for r_cp, idx in cp_map.items():
            if r_cp <= end_round:
                last_cp_filled = idx
            else:
                ts_pop[idx] = float(isl.current_member_num)
                ts_dom_c[idx] = 1.0 if isl.current_member_num <= 1 else ts_dom_c[last_cp_filled]

        # Mortality forensics
        cause_counts = Counter()
        uac_cargo_left: List[float] = []
        uac_gt50 = 0
        for m in isl.all_members:
            dr = m.death_record
            if dr:
                c = dr.get("cause", "other")
                cause_counts[c] += 1
                if c == "upkeep_after_combat":
                    cl = float(dr.get("cargo_left", 0.0))
                    uac_cargo_left.append(cl)
                    if cl >= 50.0:
                        uac_gt50 += 1

        end_stats = _direct_clear_and_pair_stats(isl)
        tail = window_summaries if window_summaries else eng.history[-min(20, len(eng.history)):]
        def _mean_key(k: str) -> float:
            if not tail:
                return 0.0
            return float(np.mean([float(h.get(k, 0.0)) for h in tail]))

        out: Dict[str, Any] = {
            "survived": float(survived),
            "timed_out": float(timed_out),
            "end_round": float(end_round),
            "elapsed_s": float(elapsed),
            "end_pop": float(isl.current_member_num),
            "max_pop": float(max_pop),
            "tail_pop": _mean_key("population"),
            "tail_vit": _mean_key("avg_vitality"),
            "tail_cargo": _mean_key("avg_cargo"),
            "tail_gini_wealth": _mean_key("gini_wealth"),
            "tail_gini_land": _mean_key("gini_land"),
            "tail_gini_cargo": _mean_key("gini_cargo"),
            "tail_clear_density": _mean_key("clear_density"),
            "tail_giant_share": _mean_key("giant_clear_component_share"),
            "tail_dom_color": _mean_key("dominant_color_share"),
            "tail_color_groups": _mean_key("color_groups"),
            "tail_color_entropy": _mean_key("color_entropy"),
            "tail_color_evenness": _mean_key("color_evenness"),
            "tail_attack_rate": _mean_key("attack_rate"),
            "tail_benefit_rate": _mean_key("benefit_rate"),
            "tail_land_rate": _mean_key("benefit_land_rate"),
            "tail_mean_gen": _mean_key("mean_generation"),
            "tail_clades": _mean_key("clade_count"),
            "cum_births": float(cum_births),
            "cum_deaths": float(cum_deaths),
            "cum_schisms": float(cum_schisms),
            "cum_color_changes": float(cum_color_changes),
            "cum_harvest": float(cum_harvest),
            "cum_consumption": float(cum_consumption),
            "cum_synergy": float(cum_synergy),
            "cum_spoilage": float(cum_spoilage),
            "cum_loot": float(cum_loot),
            "cum_steal": float(cum_steal),
            "synergy_to_harvest": float(cum_synergy / max(1e-9, cum_harvest)),
            "spoilage_to_harvest": float(cum_spoilage / max(1e-9, cum_harvest)),
            "atk_same": float(atk_same),
            "atk_diff": float(atk_diff),
            "off_same": float(off_same),
            "off_diff": float(off_diff),
            "land_off_cnt": float(land_off_cnt),
            "conquest_cnt": float(conquest_cnt),
            "max_nb_blocked": float(max_nb_blocked),
            "end_direct_clear_rate": end_stats["direct_clear_rate"],
            "end_stranger_same_color": end_stats["stranger_same_color_mean"],
            "r0_stranger_same_color": r0_stats["stranger_same_color_mean"],
            "end_rel_neg_frac": end_stats["rel_neg_frac"],
            "end_rel_zero_frac": end_stats["rel_zero_frac"],
            "end_founder_frac": end_stats["founder_frac"],
            "uac_cargo_median": float(np.median(uac_cargo_left)) if uac_cargo_left else 0.0,
            "uac_gt50_frac": float(uac_gt50 / max(1, len(uac_cargo_left))),
            "mean_step_ms": float(np.mean(step_times) * 1000.0) if step_times else 0.0,
            "total_rebuilds": float(rebuild_counter[0]),
            "rebuilds_per_round": float(np.mean(step_rebuilds)) if step_rebuilds else 0.0,
            "passable_tiles": float(np.sum(isl.land.passable)),
            "ts_pop": ts_pop,
            "ts_vit": ts_vit,
            "ts_cargo": ts_cargo,
            "ts_clr_d": ts_clr_d,
            "ts_giant": ts_giant,
            "ts_dom_c": ts_dom_c,
            "ts_c_ent": ts_c_ent,
            "ts_c_evn": ts_c_evn,
            "ts_atk_r": ts_atk_r,
            "ts_ben_r": ts_ben_r,
            "ts_rel_neg": ts_rel_neg,
            "ts_rel_zero": ts_rel_zero,
            "ts_rel_tanh": ts_rel_tanh,
            "ts_founder": ts_founder,
            "ts_dir_clr": ts_dir_clr,
            "death_causes": np.array([float(cause_counts.get(c, 0)) for c in DEATH_CAUSES], dtype=np.float64),
        }

        if record_genes:
            if isl.current_members:
                end_innate = np.mean(
                    [np.stack([m.innate_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
                    axis=0,
                )
                end_innate_std = np.std(
                    [np.stack([m.innate_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
                    axis=0,
                )
                end_learned = np.mean(
                    [np.stack([m.learned_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
                    axis=0,
                )
                learned_norms = [
                    float(np.linalg.norm(np.concatenate([m.learned_params[a] for a in Member._DECISION_NAMES])))
                    for m in isl.current_members
                ]
                out["mean_learned_norm"] = float(np.mean(learned_norms))
                out["end_innate_mean"] = end_innate
                out["end_innate_std"] = end_innate_std
                out["end_learned_mean"] = end_learned
            else:
                z = np.zeros((5, 23), dtype=np.float64)
                out["mean_learned_norm"] = 0.0
                out["end_innate_mean"] = z
                out["end_innate_std"] = z
                out["end_learned_mean"] = z
            out["init_innate_mean"] = init_innate if init_innate is not None else np.zeros((5, 23), dtype=np.float64)

        if count_rebuilds:
            out["step_times_ms"] = np.array(step_times, dtype=np.float64) * 1000.0
            out["step_pops"] = np.array(step_pops, dtype=np.float64)
            out["step_rebuilds"] = np.array(step_rebuilds, dtype=np.float64)

        return out
    finally:
        shared_island_mod._build_l1_hellinger_overlap_state = orig_builder


def _worker_call(task: Tuple[Any, ...]) -> Tuple[Any, Dict[str, Any]]:
    tag, preset, cfg_kwargs, rounds, record_genes, count_rebuilds, budget = task
    res = simulate_forensic(
        cfg_kwargs,
        preset=preset,
        rounds=rounds,
        record_genes=record_genes,
        count_rebuilds=count_rebuilds,
        time_budget_s=budget,
    )
    return tag, res


# ── Stage 1: Preset Baseline & Extinction Bottleneck Atlas ───────────────────

def run_stage1_presets(workers: int = 12) -> None:
    rounds = 250
    seeds = list(range(20))
    configs: List[Tuple[str, Optional[str], Dict[str, Any]]] = [
        ("default_15", None, {"land_shape": (15, 15), "init_member_num": 30, "free_genome_bounds": False}),
        ("default_free_15", None, {"land_shape": (15, 15), "init_member_num": 30, "free_genome_bounds": True}),
        ("modern", "modern", {}),
        ("silk_road", "silk_road", {}),
        ("tribal_wars", "tribal_wars", {}),
        ("mountain_divide", "mountain_divide", {}),
        ("classic", "classic", {}),
    ]
    tasks = [
        ((ci, si), preset, {**kw, "random_seed": s}, rounds, False, False, 35.0)
        for ci, (_, preset, kw) in enumerate(configs)
        for si, s in enumerate(seeds)
    ]
    print(f"[stage1_presets] Running {len(tasks)} runs ({len(configs)} presets x {len(seeds)} seeds x {rounds} rounds)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_worker_call, tasks))

    nc, ns = len(configs), len(seeds)
    checkpoints = np.array([c for c in CHECKPOINT_ROUNDS if c <= rounds], dtype=np.int32)
    ncp = len(checkpoints)

    scalar_keys = [
        "survived", "timed_out", "end_round", "elapsed_s", "end_pop", "max_pop",
        "tail_pop", "tail_vit", "tail_cargo", "tail_gini_wealth", "tail_clear_density",
        "tail_giant_share", "tail_dom_color", "tail_color_groups", "tail_color_entropy",
        "tail_attack_rate", "tail_benefit_rate", "tail_mean_gen", "cum_births", "cum_deaths",
        "cum_schisms", "synergy_to_harvest", "spoilage_to_harvest", "max_nb_blocked",
        "r0_stranger_same_color", "uac_cargo_median", "uac_gt50_frac", "mean_step_ms",
    ]
    arrays: Dict[str, np.ndarray] = {k: np.zeros((nc, ns), dtype=np.float64) for k in scalar_keys}
    ts_keys = [
        "ts_pop", "ts_vit", "ts_cargo", "ts_clr_d", "ts_giant", "ts_dom_c",
        "ts_c_ent", "ts_atk_r", "ts_ben_r", "ts_rel_neg", "ts_rel_zero", "ts_rel_tanh", "ts_founder", "ts_dir_clr",
    ]
    for k in ts_keys:
        arrays[k] = np.zeros((nc, ns, ncp), dtype=np.float64)
    arrays["death_causes"] = np.zeros((nc, ns, len(DEATH_CAUSES)), dtype=np.float64)

    for (ci, si), res in results:
        for k in scalar_keys:
            arrays[k][ci, si] = res[k]
        for k in ts_keys:
            arrays[k][ci, si, :] = res[k]
        arrays["death_causes"][ci, si, :] = res["death_causes"]

    names = [c[0] for c in configs]
    print("\n=== STAGE 1 SUMMARY (20 seeds x 250 rounds) ===")
    print(f"{'Preset':16s} | {'Surv':6s} | {'R_end':6s} | {'Pop(S)':7s} | {'MaxP':5s} | {'Births':6s} | {'Combat%':7s} | {'UAC_Cgo':7s} | {'MaxNbB':6s} | {'Syn/Harv':8s}")
    print("-" * 105)
    metrics: Dict[str, float] = {}
    for ci, name in enumerate(names):
        surv_mask = arrays["survived"][ci] > 0.5
        surv_rate = float(np.mean(surv_mask))
        r_med = float(np.median(arrays["end_round"][ci]))
        pop_s = float(np.median(arrays["end_pop"][ci][surv_mask])) if np.any(surv_mask) else 0.0
        max_p = float(np.max(arrays["max_pop"][ci]))
        b_med = float(np.median(arrays["cum_births"][ci]))
        dc = np.sum(arrays["death_causes"][ci], axis=0)
        tot_d = max(1.0, float(np.sum(dc)))
        combat_share = float((dc[1] + dc[2] + dc[3]) / tot_d)
        uac_med = float(np.median(arrays["uac_cargo_median"][ci]))
        max_nb = float(np.max(arrays["max_nb_blocked"][ci]))
        syn_r = float(np.mean(arrays["synergy_to_harvest"][ci]))
        print(
            f"{name:16s} | {surv_rate*100:5.1f}% | {r_med:6.1f} | {pop_s:7.1f} | {max_p:5.0f} | "
            f"{b_med:6.1f} | {combat_share*100:6.1f}% | {uac_med:7.1f} | {max_nb:6.0f} | {syn_r*100:7.1f}%"
        )
        metrics[f"{name}_surv_rate"] = surv_rate
        metrics[f"{name}_median_end_round"] = r_med
        metrics[f"{name}_combat_death_share"] = combat_share

    metrics["overall_preset_surv_rate"] = float(np.mean(arrays["survived"]))
    metrics["r0_stranger_same_color_mean"] = float(np.mean(arrays["r0_stranger_same_color"]))
    metrics["uac_cargo_gt50_frac_mean"] = float(np.mean(arrays["uac_gt50_frac"]))

    h5_path = OUT_DIR / "stage1_presets.h5"
    ds_meta = {k: {"dims": ["preset", "seed"]} for k in scalar_keys}
    for k in ts_keys:
        ds_meta[k] = {"dims": ["preset", "seed", "round"]}
    ds_meta["death_causes"] = {"dims": ["preset", "seed", "death_cause"]}

    save_h5_with_scales(
        h5_path,
        arrays=arrays,
        axes={
            "preset": (np.arange(nc, dtype=np.int32), {"label": "preset_index", "attrs": {"names": names}}),
            "seed": (np.array(seeds, dtype=np.int32), {"label": "random_seed"}),
            "round": (checkpoints, {"label": "round"}),
            "death_cause": (np.arange(len(DEATH_CAUSES), dtype=np.int32), {"label": "death_cause", "attrs": {"names": list(DEATH_CAUSES)}}),
        },
        dataset_meta=ds_meta,
        root_attrs={"study": "Stage 1 Preset Baseline Atlas", "rounds": rounds, "presets": names},
    )
    print(f"Saved {h5_path}")
    print("METRICS_JSON: " + json.dumps({k: float(v) for k, v in metrics.items()}))


# ── Stage 2: Decision Threshold x Genome Bounds Phase Diagram ────────────────

def run_stage2_threshold(workers: int = 12) -> None:
    rounds = 250
    seeds = list(range(12))
    thresholds = [-0.5, 0.0, 0.25, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50, 1.80]
    bounds_modes = [False, True]  # sign-locked vs free [-1, 1]
    base_kw = {
        "land_shape": (24, 24),
        "init_member_num": 36,
        "terrain_preset": "flat",
        "loot_efficiency": 0.75,
        "attack_cost": 2.0,
        "retaliation_rate": 0.25,
        "trade_synergy": 1.15,
    }
    tasks = [
        ((bi, ti, si), None, {**base_kw, "free_genome_bounds": fb, "decision_threshold": th, "random_seed": s}, rounds, False, False, 30.0)
        for bi, fb in enumerate(bounds_modes)
        for ti, th in enumerate(thresholds)
        for si, s in enumerate(seeds)
    ]
    print(f"[stage2_threshold] Running {len(tasks)} runs (2 bounds x {len(thresholds)} thresholds x {len(seeds)} seeds x {rounds} rounds)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_worker_call, tasks))

    nb, nt, ns = len(bounds_modes), len(thresholds), len(seeds)
    checkpoints = np.array([c for c in CHECKPOINT_ROUNDS if c <= rounds], dtype=np.int32)
    ncp = len(checkpoints)

    scalar_keys = [
        "survived", "timed_out", "end_round", "end_pop", "max_pop", "tail_pop",
        "tail_vit", "tail_cargo", "tail_gini_wealth", "tail_clear_density", "tail_giant_share",
        "tail_dom_color", "tail_color_groups", "tail_color_entropy", "tail_attack_rate",
        "tail_benefit_rate", "tail_land_rate", "tail_mean_gen", "cum_births", "cum_schisms",
        "synergy_to_harvest", "spoilage_to_harvest", "max_nb_blocked", "end_direct_clear_rate",
        "mean_step_ms",
    ]
    arrays: Dict[str, np.ndarray] = {k: np.zeros((nb, nt, ns), dtype=np.float64) for k in scalar_keys}
    arrays["death_causes"] = np.zeros((nb, nt, ns, len(DEATH_CAUSES)), dtype=np.float64)
    for tk in ("ts_pop", "ts_clr_d", "ts_giant", "ts_rel_neg", "ts_rel_zero", "ts_founder"):
        arrays[tk] = np.zeros((nb, nt, ns, ncp), dtype=np.float64)

    for (bi, ti, si), res in results:
        for k in scalar_keys:
            arrays[k][bi, ti, si] = res[k]
        arrays["death_causes"][bi, ti, si, :] = res["death_causes"]
        for tk in ("ts_pop", "ts_clr_d", "ts_giant", "ts_rel_neg", "ts_rel_zero", "ts_founder"):
            arrays[tk][bi, ti, si, :] = res[tk]

    print("\n=== STAGE 2 SUMMARY (24x24 flat, 12 seeds x 250 rounds) ===")
    metrics: Dict[str, float] = {}
    for bi, fb in enumerate(bounds_modes):
        label = "free_bounds" if fb else "sign_locked"
        print(f"\n--- {label} ---")
        print(f"{'Theta':6s} | {'Surv':6s} | {'R_end':5s} | {'Pop(S)':6s} | {'ClrD':5s} | {'DirCl':5s} | {'Giant':5s} | {'AtkR':6s} | {'BenR':6s} | {'DomC':5s} | {'Syn/H':6s} | {'ms/r':6s}")
        print("-" * 98)
        best_surv = -1.0
        best_th = 1.0
        for ti, th in enumerate(thresholds):
            sm = arrays["survived"][bi, ti] > 0.5
            sr = float(np.mean(sm))
            if sr > best_surv:
                best_surv = sr
                best_th = th
            rm = float(np.median(arrays["end_round"][bi, ti]))
            pop = float(np.median(arrays["tail_pop"][bi, ti][sm])) if np.any(sm) else 0.0
            clrd = float(np.mean(arrays["tail_clear_density"][bi, ti][sm])) if np.any(sm) else 0.0
            dcl = float(np.mean(arrays["end_direct_clear_rate"][bi, ti][sm])) if np.any(sm) else 0.0
            gnt = float(np.mean(arrays["tail_giant_share"][bi, ti][sm])) if np.any(sm) else 0.0
            atk = float(np.mean(arrays["tail_attack_rate"][bi, ti][sm])) if np.any(sm) else 0.0
            ben = float(np.mean(arrays["tail_benefit_rate"][bi, ti][sm])) if np.any(sm) else 0.0
            dom = float(np.mean(arrays["tail_dom_color"][bi, ti][sm])) if np.any(sm) else 0.0
            syn = float(np.mean(arrays["synergy_to_harvest"][bi, ti][sm])) if np.any(sm) else 0.0
            ms = float(np.mean(arrays["mean_step_ms"][bi, ti]))
            print(f"{th:6.2f} | {sr*100:5.1f}% | {rm:5.1f} | {pop:6.1f} | {clrd:5.2f} | {dcl:5.2f} | {gnt:5.2f} | {atk:6.1f} | {ben:6.1f} | {dom:5.2f} | {syn*100:5.1f}% | {ms:6.1f}")
        metrics[f"{label}_best_surv_rate"] = best_surv
        metrics[f"{label}_best_threshold"] = best_th
        metrics[f"{label}_surv_at_1p0"] = float(np.mean(arrays["survived"][bi, thresholds.index(1.00)]))

    h5_path = OUT_DIR / "stage2_threshold.h5"
    ds_meta = {k: {"dims": ["free_bounds", "threshold", "seed"]} for k in scalar_keys}
    ds_meta["death_causes"] = {"dims": ["free_bounds", "threshold", "seed", "death_cause"]}
    for tk in ("ts_pop", "ts_clr_d", "ts_giant", "ts_rel_neg", "ts_rel_zero", "ts_founder"):
        ds_meta[tk] = {"dims": ["free_bounds", "threshold", "seed", "round"]}

    save_h5_with_scales(
        h5_path,
        arrays=arrays,
        axes={
            "free_bounds": (np.array([0, 1], dtype=np.int32), {"label": "free_genome_bounds"}),
            "threshold": (np.array(thresholds, dtype=np.float64), {"label": "decision_threshold"}),
            "seed": (np.array(seeds, dtype=np.int32), {"label": "random_seed"}),
            "round": (checkpoints, {"label": "round"}),
            "death_cause": (np.arange(len(DEATH_CAUSES), dtype=np.int32), {"label": "death_cause", "attrs": {"names": list(DEATH_CAUSES)}}),
        },
        dataset_meta=ds_meta,
        root_attrs={"study": "Stage 2 Decision Threshold x Genome Bounds", "rounds": rounds},
    )
    print(f"Saved {h5_path}")
    print("METRICS_JSON: " + json.dumps({k: float(v) for k, v in metrics.items()}))


# ── Stage 3: Bio-Economy, Combat, Trade Synergy, Terrain & Founder Ablations ─

def _run_ablation_worker(task: Tuple[Any, ...]) -> Tuple[Any, Dict[str, Any]]:
    tag, mode, seed, rounds = task
    cfg = SimulationConfig(
        land_shape=(24, 24),
        init_member_num=36,
        rounds=rounds,
        random_seed=seed,
        free_genome_bounds=True,
        terrain_preset="flat",
        loot_efficiency=0.75,
        attack_cost=2.0,
        retaliation_rate=0.25,
        trade_synergy=1.15,
        prob_fight=0.0 if mode == "pacifist" else 1.0,
    )
    eng = Engine(config=cfg)
    isl = eng.island

    if mode == "zero_init_rel":
        for k, mat in isl.relationship_dict.items():
            mat.fill(0.0)
            np.fill_diagonal(mat, np.nan)
        isl.invalidate_overlap_cache()
    elif mode == "young_healthy":
        for m in isl.current_members:
            m.age = int(isl._rng.integers(18, 40))
            m.vitality = 80.0
            m.cargo = 50.0
        isl._round_snapshot = {m.id: (m.vitality, m.cargo, m.land_num) for m in isl.current_members}
    elif mode == "young_and_zero_rel":
        for m in isl.current_members:
            m.age = int(isl._rng.integers(18, 40))
            m.vitality = 80.0
            m.cargo = 50.0
        for k, mat in isl.relationship_dict.items():
            mat.fill(0.0)
            np.fill_diagonal(mat, np.nan)
        isl.invalidate_overlap_cache()
        isl._round_snapshot = {m.id: (m.vitality, m.cargo, m.land_num) for m in isl.current_members}
    elif mode == "recover_before_consume_sim":
        # Probe what happens if combat is disabled for first 20 rounds (warmup)
        pass

    t0 = time.perf_counter()
    max_pop = isl.current_member_num
    cum_births = 0
    for r in range(1, rounds + 1):
        if isl.current_member_num <= 1:
            break
        if time.perf_counter() - t0 > 30.0:
            break
        pf = 0.0 if (mode == "warmup20_nofight" and r <= 20) else (0.0 if mode == "pacifist" else 1.0)
        summ = isl.step(prob_fight=pf)
        eng.history.append(summ)
        max_pop = max(max_pop, int(summ["population"]))
        cum_births += int(summ.get("births", 0))

    end_r = len(eng.history)
    survived = float(isl.current_member_num > 1 and (end_r == rounds or (time.perf_counter() - t0) > 29.0))
    tail = eng.history[-min(50, len(eng.history)):]
    dc = Counter(m.death_record["cause"] for m in isl.all_members if m.death_record)
    return tag, {
        "survived": survived,
        "end_round": float(end_r),
        "end_pop": float(isl.current_member_num),
        "max_pop": float(max_pop),
        "tail_pop": float(np.mean([h["population"] for h in tail])) if tail else 0.0,
        "tail_atk": float(np.mean([h["attack_rate"] for h in tail])) if tail else 0.0,
        "tail_ben": float(np.mean([h["benefit_rate"] for h in tail])) if tail else 0.0,
        "tail_clr": float(np.mean([h["clear_density"] for h in tail])) if tail else 0.0,
        "tail_dom": float(np.mean([h["dominant_color_share"] for h in tail])) if tail else 0.0,
        "cum_births": float(cum_births),
        "death_causes": np.array([float(dc.get(c, 0)) for c in DEATH_CAUSES], dtype=np.float64),
    }


def run_stage3_economy(workers: int = 12) -> None:
    rounds = 250
    seeds = list(range(10))
    base_kw = {
        "land_shape": (24, 24),
        "init_member_num": 36,
        "free_genome_bounds": True,
        "terrain_preset": "flat",
        "decision_threshold": 1.0,
    }

    # 3A: Combat cost x retaliation (5 x 4 = 20 points x 10 seeds = 200 runs)
    atk_costs = [0.0, 2.0, 6.0, 12.0, 20.0]
    retals = [0.0, 0.25, 0.75, 1.50]
    tasks_a = [
        ((ai, ri, si), None, {**base_kw, "attack_cost": ac, "retaliation_rate": rt, "loot_efficiency": 0.75, "trade_synergy": 1.15, "random_seed": s}, rounds, False, False, 25.0)
        for ai, ac in enumerate(atk_costs)
        for ri, rt in enumerate(retals)
        for si, s in enumerate(seeds)
    ]

    # 3B: Trade synergy x spoilage (5 x 3 = 15 points x 8 seeds = 120 runs) at moderate combat risk
    synergies = [1.0, 1.15, 1.30, 1.60, 2.00]
    spoilages = [0.0, 0.15, 0.35]
    seeds_b = list(range(8))
    tasks_b = [
        ((yi, spi, si), None, {**base_kw, "attack_cost": 12.0, "retaliation_rate": 0.75, "trade_synergy": syn, "cargo_spoilage_rate": sp, "random_seed": s}, rounds, False, False, 25.0)
        for yi, syn in enumerate(synergies)
        for spi, sp in enumerate(spoilages)
        for si, s in enumerate(seeds_b)
    ]

    # 3C: Terrain presets x seasonal_amplitude (5 x 3 = 15 points x 8 seeds = 120 runs)
    terrains = ["flat", "oases", "mountain_split", "archipelago", "gradient"]
    seasons = [0.0, 0.20, 0.40]
    tasks_c = [
        ((ti, sei, si), None, {**base_kw, "attack_cost": 12.0, "retaliation_rate": 0.75, "terrain_preset": tr, "seasonal_amplitude": sa, "random_seed": s}, rounds, False, False, 25.0)
        for ti, tr in enumerate(terrains)
        for sei, sa in enumerate(seasons)
        for si, s in enumerate(seeds_b)
    ]

    # 3D: Founder causal ablations (6 modes x 12 seeds = 72 runs)
    abl_modes = ["baseline", "zero_init_rel", "young_healthy", "young_and_zero_rel", "warmup20_nofight", "pacifist"]
    seeds_d = list(range(12))
    tasks_d = [((mi, si), m, s, rounds) for mi, m in enumerate(abl_modes) for si, s in enumerate(seeds_d)]

    print(f"[stage3_economy] Running 3A({len(tasks_a)}) + 3B({len(tasks_b)}) + 3C({len(tasks_c)}) + 3D({len(tasks_d)}) = {len(tasks_a)+len(tasks_b)+len(tasks_c)+len(tasks_d)} runs...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res_a = list(ex.map(_worker_call, tasks_a))
        res_b = list(ex.map(_worker_call, tasks_b))
        res_c = list(ex.map(_worker_call, tasks_c))
        res_d = list(ex.map(_run_ablation_worker, tasks_d))

    # Pack 3A
    na, nr, ns = len(atk_costs), len(retals), len(seeds)
    a_surv = np.zeros((na, nr, ns))
    a_pop = np.zeros((na, nr, ns))
    a_atk = np.zeros((na, nr, ns))
    a_ben = np.zeros((na, nr, ns))
    a_clr = np.zeros((na, nr, ns))
    a_dom = np.zeros((na, nr, ns))
    a_dc = np.zeros((na, nr, ns, len(DEATH_CAUSES)))
    for (ai, ri, si), res in res_a:
        a_surv[ai, ri, si] = res["survived"]
        a_pop[ai, ri, si] = res["tail_pop"]
        a_atk[ai, ri, si] = res["tail_attack_rate"]
        a_ben[ai, ri, si] = res["tail_benefit_rate"]
        a_clr[ai, ri, si] = res["tail_clear_density"]
        a_dom[ai, ri, si] = res["tail_dom_color"]
        a_dc[ai, ri, si, :] = res["death_causes"]

    # Pack 3B
    ny, nsp, nsb = len(synergies), len(spoilages), len(seeds_b)
    b_surv = np.zeros((ny, nsp, nsb))
    b_pop = np.zeros((ny, nsp, nsb))
    b_cargo = np.zeros((ny, nsp, nsb))
    b_synh = np.zeros((ny, nsp, nsb))
    b_spoilh = np.zeros((ny, nsp, nsb))
    b_ben = np.zeros((ny, nsp, nsb))
    for (yi, spi, si), res in res_b:
        b_surv[yi, spi, si] = res["survived"]
        b_pop[yi, spi, si] = res["tail_pop"]
        b_cargo[yi, spi, si] = res["tail_cargo"]
        b_synh[yi, spi, si] = res["synergy_to_harvest"]
        b_spoilh[yi, spi, si] = res["spoilage_to_harvest"]
        b_ben[yi, spi, si] = res["tail_benefit_rate"]

    # Pack 3C
    ntr, nse = len(terrains), len(seasons)
    c_surv = np.zeros((ntr, nse, nsb))
    c_pop = np.zeros((ntr, nse, nsb))
    c_pass = np.zeros((ntr, nse, nsb))
    c_gini = np.zeros((ntr, nse, nsb))
    c_dom = np.zeros((ntr, nse, nsb))
    for (ti, sei, si), res in res_c:
        c_surv[ti, sei, si] = res["survived"]
        c_pop[ti, sei, si] = res["tail_pop"]
        c_pass[ti, sei, si] = res["passable_tiles"]
        c_gini[ti, sei, si] = res["tail_gini_wealth"]
        c_dom[ti, sei, si] = res["tail_dom_color"]

    # Pack 3D
    nm, nsd = len(abl_modes), len(seeds_d)
    d_surv = np.zeros((nm, nsd))
    d_endr = np.zeros((nm, nsd))
    d_pop = np.zeros((nm, nsd))
    d_atk = np.zeros((nm, nsd))
    d_ben = np.zeros((nm, nsd))
    d_clr = np.zeros((nm, nsd))
    d_dom = np.zeros((nm, nsd))
    d_dc = np.zeros((nm, nsd, len(DEATH_CAUSES)))
    for (mi, si), res in res_d:
        d_surv[mi, si] = res["survived"]
        d_endr[mi, si] = res["end_round"]
        d_pop[mi, si] = res["tail_pop"]
        d_atk[mi, si] = res["tail_atk"]
        d_ben[mi, si] = res["tail_ben"]
        d_clr[mi, si] = res["tail_clr"]
        d_dom[mi, si] = res["tail_dom"]
        d_dc[mi, si, :] = res["death_causes"]

    print("\n=== STAGE 3A: COMBAT COST x RETALIATION (surv%, pop(S), atkR(S), domC(S)) ===")
    for ai, ac in enumerate(atk_costs):
        row = []
        for ri, rt in enumerate(retals):
            sm = a_surv[ai, ri] > 0.5
            sr = float(np.mean(sm)) * 100
            pp = float(np.median(a_pop[ai, ri][sm])) if np.any(sm) else 0.0
            ak = float(np.mean(a_atk[ai, ri][sm])) if np.any(sm) else 0.0
            row.append(f"r={rt:4.2f}: {sr:4.0f}% N={pp:5.1f} atk={ak:4.1f}")
        print(f"cost={ac:4.1f} | " + " | ".join(row))

    print("\n=== STAGE 3B: TRADE SYNERGY x SPOILAGE (surv%, cargo(S), syn/harv%, spoil/harv%, benR(S)) ===")
    for yi, syn in enumerate(synergies):
        row = []
        for spi, sp in enumerate(spoilages):
            sm = b_surv[yi, spi] > 0.5
            sr = float(np.mean(sm)) * 100
            cg = float(np.mean(b_cargo[yi, spi][sm])) if np.any(sm) else 0.0
            sh = float(np.mean(b_synh[yi, spi][sm])) * 100 if np.any(sm) else 0.0
            sph = float(np.mean(b_spoilh[yi, spi][sm])) * 100 if np.any(sm) else 0.0
            row.append(f"sp={sp:.2f}: {sr:3.0f}% cgo={cg:5.1f} syn={sh:4.1f}% spl={sph:4.1f}%")
        print(f"syn={syn:4.2f} | " + " | ".join(row))

    print("\n=== STAGE 3C: TERRAIN x SEASONS (surv%, pop(S), tiles/agent(S), giniW(S), domC(S)) ===")
    for ti, tr in enumerate(terrains):
        row = []
        for sei, sa in enumerate(seasons):
            sm = c_surv[ti, sei] > 0.5
            sr = float(np.mean(sm)) * 100
            pp = float(np.median(c_pop[ti, sei][sm])) if np.any(sm) else 0.0
            tpa = float(np.median(c_pass[ti, sei][sm] / np.maximum(1.0, c_pop[ti, sei][sm]))) if np.any(sm) else 0.0
            gn = float(np.mean(c_gini[ti, sei][sm])) if np.any(sm) else 0.0
            row.append(f"amp={sa:.2f}: {sr:3.0f}% N={pp:5.1f} A/N={tpa:4.1f} G={gn:.2f}")
        print(f"{tr:15s} | " + " | ".join(row))

    print("\n=== STAGE 3D: FOUNDER CAUSAL ABLATIONS (12 seeds x 250 rounds) ===")
    print(f"{'Mode':20s} | {'Surv':6s} | {'R_end':5s} | {'Pop(S)':6s} | {'AtkR':5s} | {'BenR':5s} | {'ClrD':5s} | {'DomC':5s}")
    for mi, m in enumerate(abl_modes):
        sm = d_surv[mi] > 0.5
        sr = float(np.mean(sm)) * 100
        rm = float(np.median(d_endr[mi]))
        pp = float(np.median(d_pop[mi][sm])) if np.any(sm) else 0.0
        ak = float(np.mean(d_atk[mi][sm])) if np.any(sm) else 0.0
        bn = float(np.mean(d_ben[mi][sm])) if np.any(sm) else 0.0
        cl = float(np.mean(d_clr[mi][sm])) if np.any(sm) else 0.0
        dm = float(np.mean(d_dom[mi][sm])) if np.any(sm) else 0.0
        print(f"{m:20s} | {sr:5.1f}% | {rm:5.1f} | {pp:6.1f} | {ak:5.1f} | {bn:5.1f} | {cl:5.2f} | {dm:5.2f}")

    h5_path = OUT_DIR / "stage3_economy.h5"
    save_h5_with_scales(
        h5_path,
        arrays={
            "combat_surv": a_surv, "combat_pop": a_pop, "combat_atk": a_atk, "combat_ben": a_ben,
            "combat_clr": a_clr, "combat_dom": a_dom, "combat_death_causes": a_dc,
            "trade_surv": b_surv, "trade_pop": b_pop, "trade_cargo": b_cargo,
            "trade_syn_to_harv": b_synh, "trade_spoil_to_harv": b_spoilh, "trade_ben": b_ben,
            "terrain_surv": c_surv, "terrain_pop": c_pop, "terrain_passable": c_pass,
            "terrain_gini": c_gini, "terrain_dom": c_dom,
            "abl_surv": d_surv, "abl_end_round": d_endr, "abl_pop": d_pop,
            "abl_atk": d_atk, "abl_ben": d_ben, "abl_clr": d_clr, "abl_dom": d_dom, "abl_death_causes": d_dc,
        },
        axes={
            "attack_cost": (np.array(atk_costs, dtype=np.float64), {"label": "attack_cost"}),
            "retaliation_rate": (np.array(retals, dtype=np.float64), {"label": "retaliation_rate"}),
            "seed_a": (np.array(seeds, dtype=np.int32), {"label": "seed_a"}),
            "trade_synergy": (np.array(synergies, dtype=np.float64), {"label": "trade_synergy"}),
            "cargo_spoilage_rate": (np.array(spoilages, dtype=np.float64), {"label": "cargo_spoilage_rate"}),
            "seed_bc": (np.array(seeds_b, dtype=np.int32), {"label": "seed_bc"}),
            "terrain": (np.arange(ntr, dtype=np.int32), {"label": "terrain", "attrs": {"names": terrains}}),
            "seasonal_amplitude": (np.array(seasons, dtype=np.float64), {"label": "seasonal_amplitude"}),
            "ablation": (np.arange(nm, dtype=np.int32), {"label": "ablation", "attrs": {"names": abl_modes}}),
            "seed_d": (np.array(seeds_d, dtype=np.int32), {"label": "seed_d"}),
            "death_cause": (np.arange(len(DEATH_CAUSES), dtype=np.int32), {"label": "death_cause", "attrs": {"names": list(DEATH_CAUSES)}}),
        },
        dataset_meta={
            "combat_surv": {"dims": ["attack_cost", "retaliation_rate", "seed_a"]},
            "combat_pop": {"dims": ["attack_cost", "retaliation_rate", "seed_a"]},
            "combat_atk": {"dims": ["attack_cost", "retaliation_rate", "seed_a"]},
            "combat_ben": {"dims": ["attack_cost", "retaliation_rate", "seed_a"]},
            "combat_clr": {"dims": ["attack_cost", "retaliation_rate", "seed_a"]},
            "combat_dom": {"dims": ["attack_cost", "retaliation_rate", "seed_a"]},
            "combat_death_causes": {"dims": ["attack_cost", "retaliation_rate", "seed_a", "death_cause"]},
            "trade_surv": {"dims": ["trade_synergy", "cargo_spoilage_rate", "seed_bc"]},
            "trade_pop": {"dims": ["trade_synergy", "cargo_spoilage_rate", "seed_bc"]},
            "trade_cargo": {"dims": ["trade_synergy", "cargo_spoilage_rate", "seed_bc"]},
            "trade_syn_to_harv": {"dims": ["trade_synergy", "cargo_spoilage_rate", "seed_bc"]},
            "trade_spoil_to_harv": {"dims": ["trade_synergy", "cargo_spoilage_rate", "seed_bc"]},
            "trade_ben": {"dims": ["trade_synergy", "cargo_spoilage_rate", "seed_bc"]},
            "terrain_surv": {"dims": ["terrain", "seasonal_amplitude", "seed_bc"]},
            "terrain_pop": {"dims": ["terrain", "seasonal_amplitude", "seed_bc"]},
            "terrain_passable": {"dims": ["terrain", "seasonal_amplitude", "seed_bc"]},
            "terrain_gini": {"dims": ["terrain", "seasonal_amplitude", "seed_bc"]},
            "terrain_dom": {"dims": ["terrain", "seasonal_amplitude", "seed_bc"]},
            "abl_surv": {"dims": ["ablation", "seed_d"]},
            "abl_end_round": {"dims": ["ablation", "seed_d"]},
            "abl_pop": {"dims": ["ablation", "seed_d"]},
            "abl_atk": {"dims": ["ablation", "seed_d"]},
            "abl_ben": {"dims": ["ablation", "seed_d"]},
            "abl_clr": {"dims": ["ablation", "seed_d"]},
            "abl_dom": {"dims": ["ablation", "seed_d"]},
            "abl_death_causes": {"dims": ["ablation", "seed_d", "death_cause"]},
        },
        root_attrs={"study": "Stage 3 Bio-Economy, Combat, Trade, Terrain & Founder Ablations", "rounds": rounds},
    )
    metrics = {
        "combat_surv_cost0_ret0": float(np.mean(a_surv[0, 0])),
        "combat_surv_cost20_ret1p5": float(np.mean(a_surv[-1, -1])),
        "combat_max_surv": float(np.max(np.mean(a_surv, axis=2))),
        "abl_baseline_surv": float(np.mean(d_surv[0])),
        "abl_zero_init_rel_surv": float(np.mean(d_surv[1])),
        "abl_young_healthy_surv": float(np.mean(d_surv[2])),
        "abl_young_and_zero_rel_surv": float(np.mean(d_surv[3])),
        "abl_warmup20_nofight_surv": float(np.mean(d_surv[4])),
        "abl_pacifist_surv": float(np.mean(d_surv[5])),
        "trade_max_syn_to_harv": float(np.max(np.mean(b_synh, axis=2))),
    }
    print(f"Saved {h5_path}")
    print("METRICS_JSON: " + json.dumps(metrics))


def _parochialism_and_color_birth_stats(island: Any) -> Tuple[float, float, float, float]:
    """Measure normalized same-vs-diff color attack and offer rates from last round's events and borders."""
    members = island.current_members
    if len(members) <= 1:
        return 0.0, 0.0, 0.0, 0.0
    by_id = {m.id: m for m in members}
    same_opp = 0
    diff_opp = 0
    for m in members:
        cset = set(m.current_clear_list) | set(m.current_self_blocked_list)
        for nb_id in cset:
            other = by_id.get(nb_id)
            if other is None or other is m:
                continue
            if int(other.coalition_id) == int(m.coalition_id):
                same_opp += 1
            else:
                diff_opp += 1
    atk_s = sum(1 for ev in island.last_round_events if ev.get("type") == "attack" and ev.get("same_color"))
    atk_d = sum(1 for ev in island.last_round_events if ev.get("type") == "attack" and not ev.get("same_color"))
    off_s = sum(1 for ev in island.last_round_events if ev.get("type") == "offer" and ev.get("same_color"))
    off_d = sum(1 for ev in island.last_round_events if ev.get("type") == "offer" and not ev.get("same_color"))
    p_off_s = off_s / max(1, same_opp)
    p_off_d = off_d / max(1, diff_opp)
    p_atk_s = atk_s / max(1, same_opp)
    p_atk_d = atk_d / max(1, diff_opp)
    return p_off_s, p_off_d, p_atk_s, p_atk_d


def _stage4_worker(task: Tuple[Any, ...]) -> Tuple[Any, Dict[str, Any]]:
    tag, cfg_kwargs, rounds, budget = task
    cfg = SimulationConfig(rounds=rounds, **cfg_kwargs)
    t0 = time.perf_counter()
    eng = Engine(config=cfg)
    isl = eng.island

    # Track cross-color births by inspecting birth events vs parent coalitions
    cross_births = 0
    cross_birth_to_larger = 0
    tot_births = 0
    cum_schisms = 0
    cum_color_changes = 0
    p_off_s_list, p_off_d_list, p_atk_s_list, p_atk_d_list = [], [], [], []
    stranger_sc_samples = []

    orig_bear = isl._bear
    def _tracked_bear(m1, m2):
        nonlocal cross_births, cross_birth_to_larger, tot_births
        c1, c2 = int(m1.coalition_id), int(m2.coalition_id)
        sizes = isl._coalition_sizes()
        s1, s2 = sizes.get(c1, 1), sizes.get(c2, 1)
        child = orig_bear(m1, m2)
        tot_births += 1
        if c1 != c2:
            cross_births += 1
            if (s1 > s2 and int(child.coalition_id) == c1) or (s2 > s1 and int(child.coalition_id) == c2):
                cross_birth_to_larger += 1
        return child
    isl._bear = _tracked_bear

    timed_out = False
    for r in range(1, rounds + 1):
        if isl.current_member_num <= 1:
            break
        if (time.perf_counter() - t0) > budget:
            timed_out = True
            break
        summ = eng.step()
        cum_schisms += int(summ.get("schism_count", 0))
        for ev in isl.last_round_events:
            if ev.get("type") == "color_change":
                cum_color_changes += 1
        if r > rounds - 80:
            pos, pod, pas, pad = _parochialism_and_color_birth_stats(isl)
            p_off_s_list.append(pos)
            p_off_d_list.append(pod)
            p_atk_s_list.append(pas)
            p_atk_d_list.append(pad)
        if r in (1, 50, 150, rounds):
            st = _direct_clear_and_pair_stats(isl)
            if st["stranger_same_color_mean"] > 0.0:
                stranger_sc_samples.append(st["stranger_same_color_mean"])

    end_r = len(eng.history)
    survived = float(isl.current_member_num > 1 and (end_r == rounds or timed_out))
    tail = eng.history[-min(50, len(eng.history)):]
    def _mk(k):
        return float(np.mean([float(h.get(k, 0.0)) for h in tail])) if tail else 0.0

    # Also measure gene weights on same_color (index 21) at end
    sc_weights = np.zeros(5, dtype=np.float64)
    if isl.current_members:
        for ai, act in enumerate(Member._DECISION_NAMES):
            sc_weights[ai] = float(np.mean([m.innate_params[act][21] for m in isl.current_members]))

    po_s = float(np.mean(p_off_s_list)) if p_off_s_list else 0.0
    po_d = float(np.mean(p_off_d_list)) if p_off_d_list else 0.0
    pa_s = float(np.mean(p_atk_s_list)) if p_atk_s_list else 0.0
    pa_d = float(np.mean(p_atk_d_list)) if p_atk_d_list else 0.0
    return tag, {
        "survived": survived,
        "end_round": float(end_r),
        "tail_pop": _mk("population"),
        "tail_dom_color": _mk("dominant_color_share"),
        "tail_color_groups": _mk("color_groups"),
        "tail_color_entropy": _mk("color_entropy"),
        "tail_color_evenness": _mk("color_evenness"),
        "tail_attack_rate": _mk("attack_rate"),
        "tail_benefit_rate": _mk("benefit_rate"),
        "cum_schisms": float(cum_schisms),
        "cum_color_changes": float(cum_color_changes),
        "tot_births": float(tot_births),
        "cross_births": float(cross_births),
        "cross_birth_to_larger": float(cross_birth_to_larger),
        "p_off_same": po_s,
        "p_off_diff": po_d,
        "p_atk_same": pa_s,
        "p_atk_diff": pa_d,
        "parochialism": (po_s - po_d) + (pa_d - pa_s),
        "stranger_same_color": float(np.mean(stranger_sc_samples)) if stranger_sc_samples else 0.0,
        "sc_weights": sc_weights,
    }


def run_stage4_colors(workers: int = 14) -> None:
    rounds = 300
    base_kw = {
        "land_shape": (24, 24),
        "init_member_num": 36,
        "free_genome_bounds": True,
        "terrain_preset": "flat",
        "attack_cost": 12.0,
        "retaliation_rate": 0.25,
        "loot_efficiency": 0.75,
        "trade_synergy": 1.15,
    }

    # 4A: parameter_influence x color_visible (5 x 2 x 10 seeds = 100 runs)
    alphas = [0.0, 0.01, 0.05, 0.15, 0.40]
    vis_modes = [False, True]
    seeds_a = list(range(10))
    tasks_a = [
        ((vi, ai, si), {**base_kw, "color_visible": cv, "parameter_influence": a, "random_seed": s}, rounds, 25.0)
        for vi, cv in enumerate(vis_modes)
        for ai, a in enumerate(alphas)
        for si, s in enumerate(seeds_a)
    ]

    # 4B: color_inertia x fresh_schism_color (4 x 2 x 8 seeds = 64 runs)
    inertias = [0.0, 0.5, 1.5, 3.0]
    schism_modes = [False, True]
    seeds_b = list(range(8))
    tasks_b = [
        ((fi, ii, si), {**base_kw, "color_visible": True, "parameter_influence": 0.05, "color_inertia": iner, "fresh_schism_color": fsc, "random_seed": s}, rounds, 25.0)
        for fi, fsc in enumerate(schism_modes)
        for ii, iner in enumerate(inertias)
        for si, s in enumerate(seeds_b)
    ]

    print(f"[stage4_colors] Running 4A({len(tasks_a)}) + 4B({len(tasks_b)}) = {len(tasks_a)+len(tasks_b)} runs...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res_a = list(ex.map(_stage4_worker, tasks_a))
        res_b = list(ex.map(_stage4_worker, tasks_b))

    skeys = [
        "survived", "end_round", "tail_pop", "tail_dom_color", "tail_color_groups",
        "tail_color_entropy", "tail_color_evenness", "tail_attack_rate", "tail_benefit_rate",
        "cum_schisms", "cum_color_changes", "tot_births", "cross_births", "cross_birth_to_larger",
        "p_off_same", "p_off_diff", "p_atk_same", "p_atk_diff", "parochialism", "stranger_same_color",
    ]
    a_arr = {f"a_{k}": np.zeros((2, len(alphas), len(seeds_a))) for k in skeys}
    a_arr["a_sc_weights"] = np.zeros((2, len(alphas), len(seeds_a), 5))
    for (vi, ai, si), res in res_a:
        for k in skeys:
            a_arr[f"a_{k}"][vi, ai, si] = res[k]
        a_arr["a_sc_weights"][vi, ai, si, :] = res["sc_weights"]

    b_arr = {f"b_{k}": np.zeros((2, len(inertias), len(seeds_b))) for k in skeys}
    for (fi, ii, si), res in res_b:
        for k in skeys:
            b_arr[f"b_{k}"][fi, ii, si] = res[k]

    print("\n=== STAGE 4A: color_visible x parameter_influence (10 seeds x 300 rounds) ===")
    for vi, cv in enumerate(vis_modes):
        lbl = "color_VISIBLE" if cv else "color_BLIND  "
        print(f"\n--- {lbl} ---")
        print(f"{'Alpha':6s} | {'Surv':5s} | {'DomC':5s} | {'Grps':5s} | {'Ent':5s} | {'Evn':5s} | {'Schm':5s} | {'CChg':5s} | {'XBrth':5s} | {'Paroch':7s} | {'StrSC':5s} | {'w_atk':6s} {'w_off':6s} {'w_clr':6s}")
        for ai, a in enumerate(alphas):
            sm = a_arr["a_survived"][vi, ai] > 0.5
            sr = float(np.mean(sm)) * 100
            def _m(k):
                return float(np.mean(a_arr[f"a_{k}"][vi, ai][sm])) if np.any(sm) else 0.0
            w = np.mean(a_arr["a_sc_weights"][vi, ai][sm], axis=0) if np.any(sm) else np.zeros(5)
            print(
                f"{a:6.2f} | {sr:4.0f}% | {_m('tail_dom_color'):5.2f} | {_m('tail_color_groups'):5.1f} | "
                f"{_m('tail_color_entropy'):5.2f} | {_m('tail_color_evenness'):5.2f} | {_m('cum_schisms'):5.1f} | "
                f"{_m('cum_color_changes'):5.1f} | {_m('cross_births'):5.1f} | {_m('parochialism'):+7.4f} | "
                f"{_m('stranger_same_color'):5.2f} | {w[0]:+6.2f} {w[1]:+6.2f} {w[3]:+6.2f}"
            )

    print("\n=== STAGE 4B: fresh_schism_color x color_inertia (8 seeds x 300 rounds, alpha=0.05) ===")
    for fi, fsc in enumerate(schism_modes):
        lbl = "fresh_schism=True " if fsc else "fresh_schism=False"
        print(f"--- {lbl} ---")
        for ii, iner in enumerate(inertias):
            sm = b_arr["b_survived"][fi, ii] > 0.5
            sr = float(np.mean(sm)) * 100
            def _mb(k):
                return float(np.mean(b_arr[f"b_{k}"][fi, ii][sm])) if np.any(sm) else 0.0
            print(
                f"inertia={iner:3.1f} | surv={sr:3.0f}% | domC={_mb('tail_dom_color'):.2f} | grps={_mb('tail_color_groups'):4.1f} | "
                f"ent={_mb('tail_color_entropy'):.2f} | schisms={_mb('cum_schisms'):5.1f} | c_chg={_mb('cum_color_changes'):5.1f} | "
                f"x_births={_mb('cross_births'):5.1f} (to_larger={_mb('cross_birth_to_larger'):5.1f})"
            )

    h5_path = OUT_DIR / "stage4_colors.h5"
    all_arr = {**a_arr, **b_arr}
    ds_meta = {f"a_{k}": {"dims": ["color_visible", "parameter_influence", "seed_a"]} for k in skeys}
    ds_meta["a_sc_weights"] = {"dims": ["color_visible", "parameter_influence", "seed_a", "action"]}
    for k in skeys:
        ds_meta[f"b_{k}"] = {"dims": ["fresh_schism", "color_inertia", "seed_b"]}

    save_h5_with_scales(
        h5_path,
        arrays=all_arr,
        axes={
            "color_visible": (np.array([0, 1], dtype=np.int32), {"label": "color_visible"}),
            "parameter_influence": (np.array(alphas, dtype=np.float64), {"label": "parameter_influence"}),
            "seed_a": (np.array(seeds_a, dtype=np.int32), {"label": "seed_a"}),
            "fresh_schism": (np.array([0, 1], dtype=np.int32), {"label": "fresh_schism_color"}),
            "color_inertia": (np.array(inertias, dtype=np.float64), {"label": "color_inertia"}),
            "seed_b": (np.array(seeds_b, dtype=np.int32), {"label": "seed_b"}),
            "action": (np.arange(5, dtype=np.int32), {"label": "action", "attrs": {"names": list(Member._DECISION_NAMES)}}),
        },
        dataset_meta=ds_meta,
        root_attrs={"study": "Stage 4 Team Color Dynamics, Ratchet & RGB Audit", "rounds": rounds},
    )
    sm_vis = a_arr["a_survived"][1] > 0.5
    sm_bld = a_arr["a_survived"][0] > 0.5
    tot_xb = float(np.sum(a_arr["a_cross_births"]) + np.sum(b_arr["b_cross_births"]))
    tot_xbl = float(np.sum(a_arr["a_cross_birth_to_larger"]) + np.sum(b_arr["b_cross_birth_to_larger"]))
    metrics = {
        "vis_mean_dom_color": float(np.mean(a_arr["a_tail_dom_color"][1][sm_vis])) if np.any(sm_vis) else 0.0,
        "blind_mean_dom_color": float(np.mean(a_arr["a_tail_dom_color"][0][sm_bld])) if np.any(sm_bld) else 0.0,
        "vis_mean_parochialism": float(np.mean(a_arr["a_parochialism"][1][sm_vis])) if np.any(sm_vis) else 0.0,
        "blind_mean_parochialism": float(np.mean(a_arr["a_parochialism"][0][sm_bld])) if np.any(sm_bld) else 0.0,
        "stranger_same_color_mean": float(np.mean(a_arr["a_stranger_same_color"][a_arr["a_stranger_same_color"] > 0])),
        "cross_birth_to_larger_frac": float(tot_xbl / max(1.0, tot_xb)),
        "vis_mean_color_changes": float(np.mean(a_arr["a_cum_color_changes"][1][sm_vis])) if np.any(sm_vis) else 0.0,
        "vis_mean_cross_births": float(np.mean(a_arr["a_cross_births"][1][sm_vis])) if np.any(sm_vis) else 0.0,
    }
    print(f"Saved {h5_path}")
    print("METRICS_JSON: " + json.dumps(metrics))


# ── Stage 5: Evolution vs Learning Confound & 5x23 Genome Selection Forensics 

def _stage5_worker(task: Tuple[Any, ...]) -> Tuple[Any, Dict[str, Any]]:
    tag, cfg_kwargs, rounds, budget = task
    cfg = SimulationConfig(rounds=rounds, **cfg_kwargs)
    t0 = time.perf_counter()
    eng = Engine(config=cfg)
    isl = eng.island

    init_innate = np.mean(
        [np.stack([m.innate_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
        axis=0,
    )
    early_atk, early_ben, early_clr = [], [], []
    early_learned_norms = []
    timed_out = False

    for r in range(1, rounds + 1):
        if isl.current_member_num <= 1:
            break
        if (time.perf_counter() - t0) > budget:
            timed_out = True
            break
        summ = eng.step()
        if r <= 5:
            early_atk.append(float(summ["attack_rate"]))
            early_ben.append(float(summ["benefit_rate"]))
            early_clr.append(float(summ["clear_density"]))
            if isl.current_members:
                ln = np.mean([
                    float(np.linalg.norm(np.concatenate([m.learned_params[a] for a in Member._DECISION_NAMES])))
                    for m in isl.current_members
                ])
                early_learned_norms.append(ln)

    end_r = len(eng.history)
    survived = float(isl.current_member_num > 1 and (end_r == rounds or timed_out))
    tail = eng.history[-min(50, len(eng.history)):]
    def _mk(k):
        return float(np.mean([float(h.get(k, 0.0)) for h in tail])) if tail else 0.0

    if isl.current_members:
        end_innate = np.mean(
            [np.stack([m.innate_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
            axis=0,
        )
        end_innate_std = np.std(
            [np.stack([m.innate_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
            axis=0,
        )
        end_learned = np.mean(
            [np.stack([m.learned_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
            axis=0,
        )
        end_lnorm = float(np.mean([
            float(np.linalg.norm(np.concatenate([m.learned_params[a] for a in Member._DECISION_NAMES])))
            for m in isl.current_members
        ]))
        end_prod = float(np.mean([m.productivity for m in isl.current_members]))
    else:
        z = np.zeros((5, 23), dtype=np.float64)
        end_innate, end_innate_std, end_learned = z, z, z
        end_lnorm, end_prod = 0.0, 0.0

    return tag, {
        "survived": survived,
        "end_round": float(end_r),
        "tail_pop": _mk("population"),
        "tail_vit": _mk("avg_vitality"),
        "tail_cargo": _mk("avg_cargo"),
        "tail_atk": _mk("attack_rate"),
        "tail_ben": _mk("benefit_rate"),
        "tail_clr": _mk("clear_density"),
        "tail_dom": _mk("dominant_color_share"),
        "tail_gen": _mk("mean_generation"),
        "early_atk": float(np.mean(early_atk)) if early_atk else 0.0,
        "early_ben": float(np.mean(early_ben)) if early_ben else 0.0,
        "early_clr": float(np.mean(early_clr)) if early_clr else 0.0,
        "early_learned_norm": float(np.mean(early_learned_norms)) if early_learned_norms else 0.0,
        "end_learned_norm": end_lnorm,
        "end_productivity": end_prod,
        "init_innate": init_innate,
        "end_innate": end_innate,
        "end_innate_std": end_innate_std,
        "end_learned": end_learned,
    }


def run_stage5_evolution(workers: int = 14) -> None:
    rounds = 300
    seeds = list(range(12))
    base_kw = {
        "land_shape": (24, 24),
        "init_member_num": 36,
        "free_genome_bounds": True,
        "terrain_preset": "flat",
        "attack_cost": 12.0,
        "retaliation_rate": 0.25,
        "loot_efficiency": 0.75,
        "trade_synergy": 1.15,
    }
    conds = [
        ("none_sig002", {"learning_mode": "none", "mutation_mode": "sparse_gaussian", "mutation_sigma": 0.02}),
        ("none_sig008", {"learning_mode": "none", "mutation_mode": "sparse_gaussian", "mutation_sigma": 0.08}),
        ("none_sig020", {"learning_mode": "none", "mutation_mode": "sparse_gaussian", "mutation_sigma": 0.20}),
        ("none_legacy", {"learning_mode": "none", "mutation_mode": "legacy_uniform"}),
        ("baldwin_008", {"learning_mode": "baldwin", "mutation_mode": "sparse_gaussian", "mutation_sigma": 0.08}),
        ("lamarck_008", {"learning_mode": "lamarckian", "mutation_mode": "sparse_gaussian", "mutation_sigma": 0.08}),
    ]
    tasks = [
        ((ci, si), {**base_kw, **kw, "random_seed": s}, rounds, 25.0)
        for ci, (_, kw) in enumerate(conds)
        for si, s in enumerate(seeds)
    ]
    print(f"[stage5_evolution] Running {len(tasks)} runs ({len(conds)} modes x {len(seeds)} seeds x {rounds} rounds)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_stage5_worker, tasks))

    nc, ns = len(conds), len(seeds)
    skeys = [
        "survived", "end_round", "tail_pop", "tail_vit", "tail_cargo",
        "tail_atk", "tail_ben", "tail_clr", "tail_dom", "tail_gen",
        "early_atk", "early_ben", "early_clr", "early_learned_norm", "end_learned_norm", "end_productivity",
    ]
    arrays: Dict[str, np.ndarray] = {k: np.zeros((nc, ns), dtype=np.float64) for k in skeys}
    for gk in ("init_innate", "end_innate", "end_innate_std", "end_learned"):
        arrays[gk] = np.zeros((nc, ns, 5, 23), dtype=np.float64)

    for (ci, si), res in results:
        for k in skeys:
            arrays[k][ci, si] = res[k]
        for gk in ("init_innate", "end_innate", "end_innate_std", "end_learned"):
            arrays[gk][ci, si, :, :] = res[gk]

    names = [c[0] for c in conds]
    print("\n=== STAGE 5 SUMMARY: EVOLUTION vs LEARNING (12 seeds x 300 rounds) ===")
    print(f"{'Mode':13s} | {'Surv':5s} | {'Pop':5s} | {'Gen':4s} | {'Prod':5s} | {'E_Atk':5s} | {'E_Ben':5s} | {'T_Atk':5s} | {'T_Ben':5s} | {'T_Clr':5s} | {'L_r5':5s} | {'L_end':5s} | {'G_std':5s}")
    print("-" * 105)
    metrics: Dict[str, float] = {}
    for ci, name in enumerate(names):
        sm = arrays["survived"][ci] > 0.5
        sr = float(np.mean(sm))
        def _ms(k):
            return float(np.mean(arrays[k][ci][sm])) if np.any(sm) else 0.0
        def _ma(k):
            return float(np.mean(arrays[k][ci]))
        gstd = float(np.mean(arrays["end_innate_std"][ci][sm])) if np.any(sm) else 0.0
        print(
            f"{name:13s} | {sr*100:4.0f}% | {_ms('tail_pop'):5.1f} | {_ms('tail_gen'):4.1f} | {_ms('end_productivity'):5.2f} | "
            f"{_ma('early_atk'):5.1f} | {_ma('early_ben'):5.1f} | {_ms('tail_atk'):5.1f} | {_ms('tail_ben'):5.1f} | "
            f"{_ms('tail_clr'):5.2f} | {_ma('early_learned_norm'):5.2f} | {_ms('end_learned_norm'):5.2f} | {gstd:5.3f}"
        )
        metrics[f"{name}_surv_rate"] = sr
        metrics[f"{name}_early_atk"] = _ma("early_atk")
        metrics[f"{name}_early_ben"] = _ma("early_ben")
        metrics[f"{name}_end_prod"] = _ms("end_productivity")
        metrics[f"{name}_gene_std"] = gstd

    # Genome selection forensics across ALL surviving pure-selection sparse_gaussian runs (conds 0,1,2)
    deltas = []
    for ci in (0, 1, 2):
        for si in range(ns):
            if arrays["survived"][ci, si] > 0.5:
                deltas.append(arrays["end_innate"][ci, si] - arrays["init_innate"][ci, si])
    if deltas:
        d_arr = np.stack(deltas, axis=0)  # (K, 5, 23)
        mean_d = np.mean(d_arr, axis=0)
        sem_d = np.std(d_arr, axis=0, ddof=1) / max(1.0, math.sqrt(d_arr.shape[0]))
        t_stat = np.divide(mean_d, sem_d, out=np.zeros_like(mean_d), where=sem_d > 1e-9)
        flat = []
        for ai, act in enumerate(Member._DECISION_NAMES):
            for fi, feat in enumerate(Member._DECISION_INPUT_NAMES):
                flat.append((abs(t_stat[ai, fi]), mean_d[ai, fi], t_stat[ai, fi], act, feat))
        flat.sort(reverse=True)
        print(f"\n=== TOP DIRECTIONALLY SELECTED GENES (pure selection sparse_gaussian, K={d_arr.shape[0]} surviving runs) ===")
        for _, md, ts, act, feat in flat[:18]:
            print(f"  {act:11s} . {feat:22s} : delta={md:+.3f}  (t={ts:+.2f})")
        metrics["top_gene_abs_tstat"] = float(flat[0][0])
        metrics["pure_surviving_k"] = float(d_arr.shape[0])

    h5_path = OUT_DIR / "stage5_evolution.h5"
    ds_meta = {k: {"dims": ["mode", "seed"]} for k in skeys}
    for gk in ("init_innate", "end_innate", "end_innate_std", "end_learned"):
        ds_meta[gk] = {"dims": ["mode", "seed", "action", "feature"]}

    save_h5_with_scales(
        h5_path,
        arrays=arrays,
        axes={
            "mode": (np.arange(nc, dtype=np.int32), {"label": "mode", "attrs": {"names": names}}),
            "seed": (np.array(seeds, dtype=np.int32), {"label": "random_seed"}),
            "action": (np.arange(5, dtype=np.int32), {"label": "action", "attrs": {"names": list(Member._DECISION_NAMES)}}),
            "feature": (np.arange(23, dtype=np.int32), {"label": "feature", "attrs": {"names": list(Member._DECISION_INPUT_NAMES)}}),
        },
        dataset_meta=ds_meta,
        root_attrs={"study": "Stage 5 Evolution vs Learning & 5x23 Genome Selection", "rounds": rounds},
    )
    print(f"Saved {h5_path}")
    print("METRICS_JSON: " + json.dumps(metrics))


# ── Stage 6: Multi-Scale Convergence & Compute Scaling ───────────────────────

def run_stage6_scaling(workers: int = 12) -> None:
    rounds = 200
    seeds = list(range(8))
    grid_sizes = [12, 15, 20, 24, 32, 40]
    regimes = [
        ("modern_oases", {"terrain_preset": "oases", "attack_cost": 2.0, "retaliation_rate": 0.25, "loot_efficiency": 0.75, "trade_synergy": 1.15, "seasonal_amplitude": 0.15, "free_genome_bounds": True}),
        ("stable_flat", {"terrain_preset": "flat", "attack_cost": 12.0, "retaliation_rate": 0.25, "loot_efficiency": 0.75, "trade_synergy": 1.15, "seasonal_amplitude": 0.0, "free_genome_bounds": True}),
    ]
    tasks = []
    for ri, (_, rkw) in enumerate(regimes):
        for gi, L in enumerate(grid_sizes):
            n0 = max(6, int(round((L * L) / 16.0)))
            for si, s in enumerate(seeds):
                tasks.append(((ri, gi, si), None, {**rkw, "land_shape": (L, L), "init_member_num": n0, "random_seed": s}, rounds, False, True, 35.0))

    print(f"[stage6_scaling] Running {len(tasks)} runs (2 regimes x {len(grid_sizes)} grid sizes x {len(seeds)} seeds x {rounds} rounds)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_worker_call, tasks))

    nr, ng, ns = len(regimes), len(grid_sizes), len(seeds)
    skeys = [
        "survived", "timed_out", "end_round", "tail_pop", "max_pop", "tail_clear_density",
        "end_direct_clear_rate", "tail_giant_share", "tail_dom_color", "tail_attack_rate",
        "tail_benefit_rate", "max_nb_blocked", "mean_step_ms", "rebuilds_per_round", "total_rebuilds",
    ]
    arrays: Dict[str, np.ndarray] = {k: np.zeros((nr, ng, ns), dtype=np.float64) for k in skeys}
    all_step_n: List[float] = []
    all_step_ms: List[float] = []
    all_step_rb: List[float] = []

    for (ri, gi, si), res in results:
        for k in skeys:
            arrays[k][ri, gi, si] = res[k]
        sn = res.get("step_pops")
        st = res.get("step_times_ms")
        sr = res.get("step_rebuilds")
        if sn is not None and st is not None and sr is not None and len(sn) > 0:
            # Subsample every 5th step to keep compact
            all_step_n.extend(sn[::5].tolist())
            all_step_ms.extend(st[::5].tolist())
            all_step_rb.extend(sr[::5].tolist())

    step_n_arr = np.array(all_step_n, dtype=np.float64)
    step_ms_arr = np.array(all_step_ms, dtype=np.float64)
    step_rb_arr = np.array(all_step_rb, dtype=np.float64)

    # Fit log(ms) = a + gamma * log(N) for N >= 15
    mask = (step_n_arr >= 15) & (step_ms_arr > 0)
    gamma = float(np.polyfit(np.log(step_n_arr[mask]), np.log(step_ms_arr[mask]), 1)[0]) if np.sum(mask) > 10 else 0.0

    print("\n=== STAGE 6 SUMMARY: MULTI-SCALE CONVERGENCE & COMPUTE SCALING ===")
    metrics: Dict[str, float] = {"step_time_power_law_gamma": gamma}
    for ri, (rname, _) in enumerate(regimes):
        print(f"\n--- {rname} ---")
        print(f"{'Grid':6s} | {'N0':3s} | {'Surv':5s} | {'Pop(S)':6s} | {'N/A':5s} | {'A/N':4s} | {'ClrD':5s} | {'DirC':5s} | {'Gnt':4s} | {'DomC':4s} | {'MaxNbB':6s} | {'ms/r':6s} | {'Rb/r':5s}")
        for gi, L in enumerate(grid_sizes):
            n0 = max(6, int(round((L * L) / 16.0)))
            sm = arrays["survived"][ri, gi] > 0.5
            sr = float(np.mean(sm))
            pop = float(np.median(arrays["tail_pop"][ri, gi][sm])) if np.any(sm) else 0.0
            dens = pop / float(L * L) if pop > 0 else 0.0
            tpa = (L * L) / pop if pop > 0 else 0.0
            clrd = float(np.mean(arrays["tail_clear_density"][ri, gi][sm])) if np.any(sm) else 0.0
            dirc = float(np.mean(arrays["end_direct_clear_rate"][ri, gi][sm])) if np.any(sm) else 0.0
            gnt = float(np.mean(arrays["tail_giant_share"][ri, gi][sm])) if np.any(sm) else 0.0
            dom = float(np.mean(arrays["tail_dom_color"][ri, gi][sm])) if np.any(sm) else 0.0
            mnb = float(np.max(arrays["max_nb_blocked"][ri, gi]))
            ms = float(np.mean(arrays["mean_step_ms"][ri, gi][sm])) if np.any(sm) else float(np.mean(arrays["mean_step_ms"][ri, gi]))
            rb = float(np.mean(arrays["rebuilds_per_round"][ri, gi][sm])) if np.any(sm) else float(np.mean(arrays["rebuilds_per_round"][ri, gi]))
            print(f"{L:2d}x{L:<2d}  | {n0:3d} | {sr*100:4.0f}% | {pop:6.1f} | {dens:.3f} | {tpa:4.1f} | {clrd:5.2f} | {dirc:5.2f} | {gnt:4.2f} | {dom:4.2f} | {mnb:6.0f} | {ms:6.1f} | {rb:5.1f}")
            metrics[f"{rname}_L{L}_surv"] = sr
            metrics[f"{rname}_L{L}_pop_density"] = dens
            metrics[f"{rname}_L{L}_ms_per_round"] = ms
            metrics[f"{rname}_L{L}_rebuilds_per_round"] = rb

    print(f"\nEmpirical compute scaling (N >= 15): step_time_ms ~ N^{gamma:.2f} (n_samples={int(np.sum(mask))})")

    h5_path = OUT_DIR / "stage6_scaling.h5"
    ds_meta = {k: {"dims": ["regime", "grid_size", "seed"]} for k in skeys}
    arrays["step_samples_n"] = step_n_arr
    arrays["step_samples_ms"] = step_ms_arr
    arrays["step_samples_rebuilds"] = step_rb_arr
    ds_meta["step_samples_n"] = {"dims": ["sample"]}
    ds_meta["step_samples_ms"] = {"dims": ["sample"]}
    ds_meta["step_samples_rebuilds"] = {"dims": ["sample"]}

    save_h5_with_scales(
        h5_path,
        arrays=arrays,
        axes={
            "regime": (np.arange(nr, dtype=np.int32), {"label": "regime", "attrs": {"names": [r[0] for r in regimes]}}),
            "grid_size": (np.array(grid_sizes, dtype=np.int32), {"label": "grid_L"}),
            "seed": (np.array(seeds, dtype=np.int32), {"label": "random_seed"}),
            "sample": (np.arange(len(step_n_arr), dtype=np.int32), {"label": "step_sample"}),
        },
        dataset_meta=ds_meta,
        root_attrs={"study": "Stage 6 Multi-Scale Convergence & Compute Scaling", "rounds": rounds, "gamma": gamma},
    )
    print(f"Saved {h5_path}")
    print("METRICS_JSON: " + json.dumps(metrics))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=["stage1_presets", "stage2_threshold", "stage3_economy", "stage4_colors", "stage5_evolution", "stage6_scaling"],
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.stage == "stage1_presets":
        run_stage1_presets(workers=args.workers)
    elif args.stage == "stage2_threshold":
        run_stage2_threshold(workers=args.workers)
    elif args.stage == "stage3_economy":
        run_stage3_economy(workers=args.workers)
    elif args.stage == "stage4_colors":
        run_stage4_colors(workers=args.workers)
    elif args.stage == "stage5_evolution":
        run_stage5_evolution(workers=args.workers)
    elif args.stage == "stage6_scaling":
        run_stage6_scaling(workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
