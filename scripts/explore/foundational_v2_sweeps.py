#!/usr/bin/env python3
"""Post-fix v2 foundational parameter study of Evolutionary Leviathan (Stages 1-6).

Studies the stabilized v2 world rules (A-02) across survival & causal fix ablations,
organic memory & economy/ecology phase diagrams, exact team sight & coexistence,
pure 5x23 genome selection, clean within-lifetime learning, and compute/finite-size
scaling up to 50x50 maps. Saves float64 HDF5 files with dimension scales and prints
progress lines `[i/N] <stage>` plus one `METRICS_JSON: {...}` summary per run.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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
import shared.island as shared_island_mod

OUT_DIR = REPO_ROOT / "runs" / "foundational_v2"
LEMMATA_PYTHON = Path("/home/dychen/tools/lemmata/.venv/bin/python")
H5_EXPORT_SCRIPT = REPO_ROOT / "scripts" / "explore" / "h5_export.py"

CHECKPOINT_ROUNDS = (0, 5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 300)
DEATH_CAUSES = ("starvation", "combat_killed", "upkeep_after_combat", "combat_recoil", "old_age")


def save_h5_with_scales(
    h5_path: Path,
    arrays: Dict[str, np.ndarray],
    axes: Dict[str, Tuple[np.ndarray, Dict[str, Any]]],
    dataset_meta: Dict[str, Dict[str, Any]],
    root_attrs: Dict[str, Any],
) -> None:
    """Write arrays + axis scales via temporary .npz into float64 HDF5 with dimension scales."""
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = h5_path.with_suffix(".tmp.npz")
    tmp_meta = h5_path.with_suffix(".tmp.meta.json")
    payload = {}
    for k, v in arrays.items():
        arr = np.asarray(v)
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64, copy=False)
        payload[k] = arr
    meta_axes: Dict[str, Any] = {}
    for axis_name, (axis_vals, info) in axes.items():
        av = np.asarray(axis_vals)
        if np.issubdtype(av.dtype, np.floating):
            av = av.astype(np.float64, copy=False)
        payload[f"axis__{axis_name}"] = av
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


def _pair_and_memory_stats(island: Any) -> Dict[str, float]:
    """Compute relationship memory forensics, direct clear rate, and actual v21 same_color stats."""
    members = island.current_members
    n = len(members)
    if n <= 1:
        return {
            "direct_clear_rate": 0.0,
            "stranger_v21_mean": 0.0,
            "teammate_v21_mean": 1.0,
            "rel_neg_frac": 0.0,
            "rel_zero_frac": 1.0,
            "rel_abs_tanh_mean": 0.0,
            "founder_frac": float(sum(1 for m in members if m.generation == 0) / max(1, n)),
            "max_nb_blocked": 0.0,
            "mean_clear_deg": 0.0,
        }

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

    # Actual v21 same_color input under active config
    cfg = island.config
    colors = np.array([m._current_color for m in members], dtype=float)
    cids = np.array([int(m.coalition_id) for m in members], dtype=int)
    diff = colors[:, None, :] - colors[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))
    exact_match = np.all(np.abs(diff) <= 1e-5, axis=2)
    if not cfg.color_visible:
        v21 = np.zeros((n, n), dtype=float)
    elif getattr(cfg, "color_similarity_mode", "exact") == "legacy_rgb":
        v21 = np.where(exact_match, 1.0, np.clip(1.0 - dists / 441.6729559, 0.0, 1.0))
    else:
        v21 = np.where(exact_match, 1.0, 0.0)

    off = ~np.eye(n, dtype=bool)
    diff_team = off & (cids[:, None] != cids[None, :])
    same_team = off & (cids[:, None] == cids[None, :])
    stranger_v21 = float(np.mean(v21[diff_team])) if np.any(diff_team) else 0.0
    teammate_v21 = float(np.mean(v21[same_team])) if np.any(same_team) else 1.0

    founder_frac = sum(1 for m in members if m.generation == 0) / float(n)
    max_nb_blk = float(max(len(m.current_neighbor_blocked_list) for m in members))
    mean_clr_deg = float(np.mean([len(m.current_clear_list) for m in members]))

    return {
        "direct_clear_rate": float(direct_clear_rate),
        "stranger_v21_mean": stranger_v21,
        "teammate_v21_mean": teammate_v21,
        "rel_neg_frac": float(rel_neg_frac),
        "rel_zero_frac": float(rel_zero_frac),
        "rel_abs_tanh_mean": float(rel_abs_tanh_mean),
        "founder_frac": float(founder_frac),
        "max_nb_blocked": max_nb_blk,
        "mean_clear_deg": mean_clr_deg,
    }


def _parochialism_index(
    atk_same: int,
    atk_diff: int,
    off_same: int,
    off_diff: int,
    same_pair_share: float,
) -> float:
    """Compute normalized in-group favoritism / out-group hostility index Pi in [-1, 1].

    Uses observed same-color vs different-color offer and attack counts normalized by
    mean same-team pair opportunity share p_same = sum_k (n_k/N)^2 (clamped away from 0/1).
    """
    p_s = float(np.clip(same_pair_share, 0.05, 0.95))
    p_d = 1.0 - p_s
    terms: List[float] = []
    if (off_same + off_diff) >= 4:
        r_os = off_same / p_s
        r_od = off_diff / p_d
        terms.append((r_os - r_od) / max(1e-9, r_os + r_od))
    if (atk_same + atk_diff) >= 4:
        r_as = atk_same / p_s
        r_ad = atk_diff / p_d
        terms.append((r_ad - r_as) / max(1e-9, r_ad + r_as))
    if not terms:
        return 0.0
    return float(np.mean(terms))


def simulate_v2(
    cfg_kwargs: Dict[str, Any],
    *,
    preset: Optional[str] = None,
    rounds: int = 250,
    record_genes: bool = False,
    count_rebuilds: bool = False,
    track_birth_bias: bool = False,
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

        cross_births = [0]
        larger_parent_picks = [0]
        strict_diff_births = [0]
        if track_birth_bias:
            orig_bear = isl._bear
            def _tracked_bear(m1, m2):
                c1, c2 = int(m1.coalition_id), int(m2.coalition_id)
                sizes = isl._coalition_sizes() if c1 != c2 else None
                child = orig_bear(m1, m2)
                if c1 != c2 and sizes is not None:
                    cross_births[0] += 1
                    s1 = sizes.get(c1, 1)
                    s2 = sizes.get(c2, 1)
                    if s1 != s2:
                        strict_diff_births[0] += 1
                        big_cid = c1 if s1 > s2 else c2
                        if int(child.coalition_id) == big_cid:
                            larger_parent_picks[0] += 1
                return child
            isl._bear = _tracked_bear

        init_innate = None
        if record_genes and isl.current_members:
            init_innate = np.mean(
                [np.stack([m.innate_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
                axis=0,
            )

        r0_stats = _pair_and_memory_stats(isl)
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
        same_pair_shares: List[float] = []
        step_times_ms: List[float] = []
        step_pops: List[int] = []
        step_rebuilds: List[int] = []
        window_summaries: List[Dict[str, Any]] = []

        for r in range(1, rounds + 1):
            if isl.current_member_num <= 1:
                break

            rb_before = rebuild_counter[0]
            ts0 = time.perf_counter()
            summ = eng.step()
            dt_ms = (time.perf_counter() - ts0) * 1000.0
            rb_delta = rebuild_counter[0] - rb_before

            step_times_ms.append(dt_ms)
            step_pops.append(int(summ["population"]))
            step_rebuilds.append(int(rb_delta))

            max_pop = max(max_pop, int(summ["population"]))
            cum_harvest += float(summ.get("production_total", 0.0))
            cum_consumption += float(summ.get("consumption_total", 0.0))
            cum_births += int(summ.get("births", 0))
            cum_deaths += int(summ.get("deaths", 0))
            cum_schisms += int(summ.get("schism_count", 0))

            # Track same-color pair share for exact parochialism normalization
            if isl.current_member_num >= 2:
                cc = Counter(tuple(int(c) for c in m._current_color) for m in isl.current_members)
                n_now = isl.current_member_num
                same_pairs = sum(v * (v - 1) for v in cc.values())
                same_pair_shares.append(same_pairs / float(n_now * (n_now - 1)))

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
                st = _pair_and_memory_stats(isl)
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
        survived = bool(end_round == rounds and isl.current_member_num > 1)

        last_cp_filled = 0
        for r_cp, idx in cp_map.items():
            if r_cp <= end_round:
                last_cp_filled = idx
            else:
                ts_pop[idx] = float(isl.current_member_num)
                ts_dom_c[idx] = 1.0 if isl.current_member_num <= 1 else ts_dom_c[last_cp_filled]

        cause_counts = Counter()
        uac_gt50 = 0
        for m in isl.all_members:
            dr = m.death_record
            if dr:
                c = dr.get("cause", "other")
                cause_counts[c] += 1
                if c == "upkeep_after_combat" and float(dr.get("cargo_left", 0.0)) >= 50.0:
                    uac_gt50 += 1

        end_stats = _pair_and_memory_stats(isl)
        tail = window_summaries if window_summaries else eng.history[-min(20, len(eng.history)):]

        def _mean_key(k: str) -> float:
            if not tail:
                return 0.0
            return float(np.mean([float(h.get(k, 0.0)) for h in tail]))

        mean_same_share = float(np.mean(same_pair_shares)) if same_pair_shares else 0.5
        parochialism = _parochialism_index(atk_same, atk_diff, off_same, off_diff, mean_same_share)

        out: Dict[str, Any] = {
            "survived": float(survived),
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
            "parochialism": float(parochialism),
            "land_offers": float(land_off_cnt),
            "conquests": float(conquest_cnt),
            "max_nb_blocked": float(max_nb_blocked),
            "total_rebuilds": float(rebuild_counter[0]),
            "mean_step_ms": float(np.mean(step_times_ms)) if step_times_ms else 0.0,
            "p90_step_ms": float(np.percentile(step_times_ms, 90)) if step_times_ms else 0.0,
            "stranger_v21_r0": float(r0_stats["stranger_v21_mean"]),
            "stranger_v21_end": float(end_stats["stranger_v21_mean"]),
            "direct_clear_end": float(end_stats["direct_clear_rate"]),
            "uac_gt50": float(uac_gt50),
            "cross_births": float(cross_births[0]),
            "strict_diff_births": float(strict_diff_births[0]),
            "larger_parent_picks": float(larger_parent_picks[0]),
            "end_prod_mean": float(np.mean([m.productivity for m in isl.current_members])) if isl.current_members else 0.0,
            "death_causes": np.array([float(cause_counts.get(c, 0)) for c in DEATH_CAUSES], dtype=np.float64),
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
            "step_times_ms": np.array(step_times_ms, dtype=np.float64),
            "step_pops": np.array(step_pops, dtype=np.float64),
            "step_rebuilds": np.array(step_rebuilds, dtype=np.float64),
        }

        if record_genes:
            n_act = len(Member._DECISION_NAMES)
            n_in = len(Member._DECISION_INPUT_NAMES)
            out["init_innate"] = init_innate if init_innate is not None else np.zeros((n_act, n_in), dtype=np.float64)
            if isl.current_members:
                inn = np.stack(
                    [np.stack([m.innate_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
                    axis=0,
                )
                lrn = np.stack(
                    [np.stack([m.learned_params[a] for a in Member._DECISION_NAMES]) for m in isl.current_members],
                    axis=0,
                )
                out["end_innate"] = np.mean(inn, axis=0)
                out["end_innate_std"] = np.std(inn, axis=0)
                out["end_learned"] = np.mean(lrn, axis=0)
            else:
                out["end_innate"] = np.zeros((n_act, n_in), dtype=np.float64)
                out["end_innate_std"] = np.zeros((n_act, n_in), dtype=np.float64)
                out["end_learned"] = np.zeros((n_act, n_in), dtype=np.float64)

        return out
    finally:
        shared_island_mod._build_l1_hellinger_overlap_state = orig_builder


def _worker(task: Tuple[Any, ...]) -> Tuple[Any, Dict[str, Any]]:
    key, cfg_kwargs, preset, rounds, rec_genes, cnt_rb, trk_bb = task
    return key, simulate_v2(
        cfg_kwargs,
        preset=preset,
        rounds=rounds,
        record_genes=rec_genes,
        count_rebuilds=cnt_rb,
        track_birth_bias=trk_bb,
    )


def _run_pool(tasks: List[Tuple[Any, ...]], max_workers: int, label: str) -> Dict[Any, Dict[str, Any]]:
    out: Dict[Any, Dict[str, Any]] = {}
    total = len(tasks)
    done = 0
    report_every = max(1, total // 4)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for fut in as_completed(futs):
            key, res = fut.result()
            out[key] = res
            done += 1
            if done == total or done % report_every == 0:
                print(f"  [{done}/{total}] {label}", flush=True)
    return out


# ── Stage 1: Presets, Decision Threshold Landscape & Causal Fix Ablations (F-07) ─

def run_stage1(workers: int) -> None:
    print("[1/3] stage1A_presets (7 configs x 20 seeds x 250 rounds)", flush=True)
    rounds = 250
    seeds_p = list(range(100, 120))
    preset_specs: List[Tuple[str, Optional[str], Dict[str, Any]]] = [
        ("default_15", None, {"land_shape": (15, 15), "init_member_num": 30, "free_genome_bounds": False}),
        ("default_free_15", None, {"land_shape": (15, 15), "init_member_num": 30, "free_genome_bounds": True}),
        ("modern", "modern", {}),
        ("silk_road", "silk_road", {}),
        ("tribal_wars", "tribal_wars", {}),
        ("mountain_divide", "mountain_divide", {}),
        ("classic", "classic", {}),
    ]
    tasks_1a = []
    for ci, (cname, preset, kw) in enumerate(preset_specs):
        for si, sd in enumerate(seeds_p):
            d = dict(kw)
            d["random_seed"] = sd
            tasks_1a.append(((ci, si), d, preset, rounds, False, False, False))
    res_1a = _run_pool(tasks_1a, workers, "stage1A_presets")

    print("[2/3] stage1B_thresholds (2 bounds x 10 thresholds x 12 seeds x 250 rounds)", flush=True)
    thresholds = np.array([-0.5, 0.0, 0.3, 0.6, 0.8, 1.0, 1.25, 1.5, 1.8, 2.2], dtype=np.float64)
    seeds_t = list(range(200, 212))
    tasks_1b = []
    for bi, fb in enumerate((False, True)):
        for ti, th in enumerate(thresholds):
            for si, sd in enumerate(seeds_t):
                kw = {
                    "land_shape": (24, 24),
                    "init_member_num": 36,
                    "free_genome_bounds": fb,
                    "decision_threshold": float(th),
                    "random_seed": sd,
                }
                tasks_1b.append(((bi, ti, si), kw, None, rounds, False, False, False))
    res_1b = _run_pool(tasks_1b, workers, "stage1B_thresholds")

    print("[3/3] stage1C_causal_ablations (7 ladder rungs x 12 seeds x 250 rounds)", flush=True)
    seeds_a = list(range(300, 312))
    v1_base = {
        "land_shape": (24, 24),
        "init_member_num": 36,
        "free_genome_bounds": True,
        "init_relation_mode": "legacy_random",
        "init_demographics_mode": "legacy_wide",
        "recover_before_upkeep": False,
        "color_similarity_mode": "legacy_rgb",
        "birth_color_mode": "majority_parent",
    }
    ablation_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("v1_all_legacy", dict(v1_base)),
        ("+zero_rel", {**v1_base, "init_relation_mode": "zero"}),
        ("+balanced_demo", {**v1_base, "init_relation_mode": "zero", "init_demographics_mode": "balanced"}),
        ("+recover_first", {**v1_base, "init_relation_mode": "zero", "init_demographics_mode": "balanced", "recover_before_upkeep": True}),
        ("v2_all_fixes", {**v1_base, "init_relation_mode": "zero", "init_demographics_mode": "balanced", "recover_before_upkeep": True, "color_similarity_mode": "exact", "birth_color_mode": "random_parent"}),
        ("only_recover_first", {**v1_base, "recover_before_upkeep": True}),
        ("v2_pacifist", {**v1_base, "init_relation_mode": "zero", "init_demographics_mode": "balanced", "recover_before_upkeep": True, "color_similarity_mode": "exact", "birth_color_mode": "random_parent", "prob_fight": 0.0}),
    ]
    tasks_1c = []
    for ai, (aname, kw) in enumerate(ablation_specs):
        for si, sd in enumerate(seeds_a):
            d = dict(kw)
            d["random_seed"] = sd
            tasks_1c.append(((ai, si), d, None, rounds, False, False, False))
    res_1c = _run_pool(tasks_1c, workers, "stage1C_causal_ablations")

    n_cfg = len(preset_specs)
    n_sp = len(seeds_p)
    n_cp = len([c for c in CHECKPOINT_ROUNDS if c <= rounds])
    scalar_keys = [
        "survived", "end_round", "end_pop", "max_pop", "tail_pop", "tail_vit", "tail_cargo",
        "tail_gini_wealth", "tail_clear_density", "tail_giant_share", "tail_dom_color",
        "tail_color_groups", "tail_attack_rate", "tail_benefit_rate", "tail_mean_gen",
        "uac_gt50", "cum_deaths", "cum_births", "parochialism",
    ]
    arrays: Dict[str, np.ndarray] = {}
    dmeta: Dict[str, Dict[str, Any]] = {}
    for k in scalar_keys:
        arr = np.zeros((n_cfg, n_sp), dtype=np.float64)
        for ci in range(n_cfg):
            for si in range(n_sp):
                arr[ci, si] = res_1a[(ci, si)][k]
        arrays[f"presets/{k}"] = arr
        dmeta[f"presets/{k}"] = {"axes": ["preset_idx", "seed_preset"]}

    dc_arr = np.zeros((n_cfg, n_sp, len(DEATH_CAUSES)), dtype=np.float64)
    ts_pop_arr = np.zeros((n_cfg, n_sp, n_cp), dtype=np.float64)
    ts_rel_tanh_arr = np.zeros((n_cfg, n_sp, n_cp), dtype=np.float64)
    ts_rel_neg_arr = np.zeros((n_cfg, n_sp, n_cp), dtype=np.float64)
    ts_founder_arr = np.zeros((n_cfg, n_sp, n_cp), dtype=np.float64)
    for ci in range(n_cfg):
        for si in range(n_sp):
            r = res_1a[(ci, si)]
            dc_arr[ci, si, :] = r["death_causes"]
            ts_pop_arr[ci, si, :] = r["ts_pop"]
            ts_rel_tanh_arr[ci, si, :] = r["ts_rel_tanh"]
            ts_rel_neg_arr[ci, si, :] = r["ts_rel_neg"]
            ts_founder_arr[ci, si, :] = r["ts_founder"]
    arrays["presets/death_causes"] = dc_arr
    dmeta["presets/death_causes"] = {"axes": ["preset_idx", "seed_preset", "cause_idx"]}
    for name, arr in [
        ("presets/ts_pop", ts_pop_arr),
        ("presets/ts_rel_tanh", ts_rel_tanh_arr),
        ("presets/ts_rel_neg", ts_rel_neg_arr),
        ("presets/ts_founder", ts_founder_arr),
    ]:
        arrays[name] = arr
        dmeta[name] = {"axes": ["preset_idx", "seed_preset", "checkpoint_round"]}

    # Stage 1B threshold arrays
    for k in ("survived", "end_round", "tail_pop", "tail_attack_rate", "tail_benefit_rate", "tail_clear_density", "tail_dom_color", "tail_gini_wealth"):
        arr = np.zeros((2, len(thresholds), len(seeds_t)), dtype=np.float64)
        for bi in range(2):
            for ti in range(len(thresholds)):
                for si in range(len(seeds_t)):
                    arr[bi, ti, si] = res_1b[(bi, ti, si)][k]
        arrays[f"threshold/{k}"] = arr
        dmeta[f"threshold/{k}"] = {"axes": ["bounds_idx", "decision_threshold", "seed_thresh"]}

    # Stage 1C ablation arrays
    n_ab = len(ablation_specs)
    ab_dc = np.zeros((n_ab, len(seeds_a), len(DEATH_CAUSES)), dtype=np.float64)
    for k in ("survived", "end_round", "tail_pop", "tail_attack_rate", "tail_dom_color", "uac_gt50", "cum_deaths"):
        arr = np.zeros((n_ab, len(seeds_a)), dtype=np.float64)
        for ai in range(n_ab):
            for si in range(len(seeds_a)):
                arr[ai, si] = res_1c[(ai, si)][k]
                if k == "survived":
                    ab_dc[ai, si, :] = res_1c[(ai, si)]["death_causes"]
        arrays[f"ablation/{k}"] = arr
        dmeta[f"ablation/{k}"] = {"axes": ["ablation_idx", "seed_ablation"]}
    arrays["ablation/death_causes"] = ab_dc
    dmeta["ablation/death_causes"] = {"axes": ["ablation_idx", "seed_ablation", "cause_idx"]}

    axes = {
        "preset_idx": (np.arange(n_cfg, dtype=np.int32), {"labels": [x[0] for x in preset_specs]}),
        "seed_preset": (np.array(seeds_p, dtype=np.int32), {}),
        "cause_idx": (np.arange(len(DEATH_CAUSES), dtype=np.int32), {"labels": list(DEATH_CAUSES)}),
        "checkpoint_round": (np.array([c for c in CHECKPOINT_ROUNDS if c <= rounds], dtype=np.int32), {"units": "rounds"}),
        "bounds_idx": (np.arange(2, dtype=np.int32), {"labels": ["sign_locked", "free_bounds"]}),
        "decision_threshold": (thresholds, {"units": "score"}),
        "seed_thresh": (np.array(seeds_t, dtype=np.int32), {}),
        "ablation_idx": (np.arange(n_ab, dtype=np.int32), {"labels": [x[0] for x in ablation_specs]}),
        "seed_ablation": (np.array(seeds_a, dtype=np.int32), {}),
    }
    h5_path = OUT_DIR / "stage1_survival_and_ablations.h5"
    save_h5_with_scales(h5_path, arrays, axes, dmeta, {"stage": "stage1_v2", "rounds": rounds})

    # Compute summary metrics
    surv_by_preset = {preset_specs[ci][0]: float(np.mean(arrays["presets/survived"][ci])) for ci in range(n_cfg)}
    v2_6_surv = float(np.mean(arrays["presets/survived"][:6]))
    all_7_surv = float(np.mean(arrays["presets/survived"]))
    ab_surv = {ablation_specs[ai][0]: float(np.mean(arrays["ablation/survived"][ai])) for ai in range(n_ab)}
    uac_v2_tot = float(np.sum(dc_arr[:6, :, 2]))
    uac_v2_gt50 = float(np.sum(arrays["presets/uac_gt50"][:6]))
    metrics = {
        "v2_6preset_survival": round(v2_6_surv, 4),
        "all_7preset_survival": round(all_7_surv, 4),
        "modern_survival": round(surv_by_preset["modern"], 4),
        "default_15_survival": round(surv_by_preset["default_15"], 4),
        "tribal_wars_survival": round(surv_by_preset["tribal_wars"], 4),
        "classic_survival": round(surv_by_preset["classic"], 4),
        "thresh_sign_peak_surv": round(float(np.max(np.mean(arrays["threshold/survived"][0], axis=1))), 4),
        "thresh_free_peak_surv": round(float(np.max(np.mean(arrays["threshold/survived"][1], axis=1))), 4),
        "ablation_v1_legacy_surv": round(ab_surv["v1_all_legacy"], 4),
        "ablation_only_recover_surv": round(ab_surv["only_recover_first"], 4),
        "ablation_v2_all_surv": round(ab_surv["v2_all_fixes"], 4),
        "v2_uac_gt50_share": round(uac_v2_gt50 / max(1.0, uac_v2_tot), 4),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


# ── Stage 2: Organic Memory, Combat/Trade Economics & Spatial Ecology (F-08) ───

def run_stage2(workers: int) -> None:
    rounds = 250
    base = {"land_shape": (24, 24), "init_member_num": 36, "free_genome_bounds": True}

    print("[1/4] stage2A_combat (5 attack_cost x 5 retaliation x 8 seeds)", flush=True)
    costs = np.array([0.0, 1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    rets = np.array([0.0, 0.15, 0.30, 0.50, 0.80], dtype=np.float64)
    seeds_c = list(range(400, 408))
    tasks_2a = []
    for ci, ac in enumerate(costs):
        for ri, rt in enumerate(rets):
            for si, sd in enumerate(seeds_c):
                tasks_2a.append(((ci, ri, si), {**base, "attack_cost": float(ac), "retaliation_rate": float(rt), "random_seed": sd}, None, rounds, False, False, False))
    res_2a = _run_pool(tasks_2a, workers, "stage2A_combat")

    print("[2/4] stage2B_trade (5 synergy x 3 spoilage x 8 seeds)", flush=True)
    syns = np.array([1.0, 1.15, 1.30, 1.60, 2.00], dtype=np.float64)
    spoils = np.array([0.0, 0.05, 0.15], dtype=np.float64)
    seeds_t = list(range(420, 428))
    tasks_2b = []
    for yi, sy in enumerate(syns):
        for pi, sp in enumerate(spoils):
            for si, sd in enumerate(seeds_t):
                tasks_2b.append(((yi, pi, si), {**base, "trade_synergy": float(sy), "cargo_spoilage_rate": float(sp), "random_seed": sd}, None, rounds, False, False, False))
    res_2b = _run_pool(tasks_2b, workers, "stage2B_trade")

    print("[3/4] stage2C_ecology (5 terrains x 3 seasonal_amp x 8 seeds)", flush=True)
    terrains = ("flat", "oases", "mountain_split", "archipelago", "gradient")
    amps = np.array([0.0, 0.20, 0.40], dtype=np.float64)
    seeds_e = list(range(440, 448))
    tasks_2c = []
    for ti, tn in enumerate(terrains):
        for ai, am in enumerate(amps):
            for si, sd in enumerate(seeds_e):
                tasks_2c.append(((ti, ai, si), {**base, "terrain_preset": tn, "seasonal_amplitude": float(am), "random_seed": sd}, None, rounds, False, False, False))
    res_2c = _run_pool(tasks_2c, workers, "stage2C_ecology")

    print("[4/4] stage2D_memory_trace (zero vs legacy_random x 12 seeds)", flush=True)
    seeds_m = list(range(460, 472))
    tasks_2d = []
    for mi, mode in enumerate(("zero", "legacy_random")):
        for si, sd in enumerate(seeds_m):
            tasks_2d.append(((mi, si), {**base, "init_relation_mode": mode, "random_seed": sd}, None, rounds, False, False, False))
    res_2d = _run_pool(tasks_2d, workers, "stage2D_memory_trace")

    arrays: Dict[str, np.ndarray] = {}
    dmeta: Dict[str, Dict[str, Any]] = {}
    for k in ("survived", "tail_pop", "tail_attack_rate", "tail_benefit_rate", "tail_gini_wealth", "tail_dom_color", "tail_cargo", "cum_loot", "conquests"):
        arr = np.zeros((len(costs), len(rets), len(seeds_c)), dtype=np.float64)
        for ci in range(len(costs)):
            for ri in range(len(rets)):
                for si in range(len(seeds_c)):
                    arr[ci, ri, si] = res_2a[(ci, ri, si)][k]
        arrays[f"combat/{k}"] = arr
        dmeta[f"combat/{k}"] = {"axes": ["attack_cost", "retaliation_rate", "seed_8"]}

    for k in ("survived", "tail_pop", "tail_cargo", "tail_benefit_rate", "tail_attack_rate", "synergy_to_harvest", "spoilage_to_harvest", "tail_gini_wealth"):
        arr = np.zeros((len(syns), len(spoils), len(seeds_t)), dtype=np.float64)
        for yi in range(len(syns)):
            for pi in range(len(spoils)):
                for si in range(len(seeds_t)):
                    arr[yi, pi, si] = res_2b[(yi, pi, si)][k]
        arrays[f"trade/{k}"] = arr
        dmeta[f"trade/{k}"] = {"axes": ["trade_synergy", "cargo_spoilage_rate", "seed_8"]}

    for k in ("survived", "tail_pop", "tail_cargo", "tail_gini_wealth", "tail_dom_color", "tail_color_groups", "tail_clear_density", "tail_attack_rate"):
        arr = np.zeros((len(terrains), len(amps), len(seeds_e)), dtype=np.float64)
        for ti in range(len(terrains)):
            for ai in range(len(amps)):
                for si in range(len(seeds_e)):
                    arr[ti, ai, si] = res_2c[(ti, ai, si)][k]
        arrays[f"ecology/{k}"] = arr
        dmeta[f"ecology/{k}"] = {"axes": ["terrain_idx", "seasonal_amplitude", "seed_8"]}

    n_cp = len([c for c in CHECKPOINT_ROUNDS if c <= rounds])
    for k in ("ts_rel_tanh", "ts_rel_neg", "ts_rel_zero", "ts_founder", "ts_pop"):
        arr = np.zeros((2, len(seeds_m), n_cp), dtype=np.float64)
        for mi in range(2):
            for si in range(len(seeds_m)):
                arr[mi, si, :] = res_2d[(mi, si)][k]
        arrays[f"memory/{k}"] = arr
        dmeta[f"memory/{k}"] = {"axes": ["rel_mode_idx", "seed_12", "checkpoint_round"]}

    axes = {
        "attack_cost": (costs, {"units": "vitality"}),
        "retaliation_rate": (rets, {"units": "fraction"}),
        "trade_synergy": (syns, {"units": "multiplier"}),
        "cargo_spoilage_rate": (spoils, {"units": "fraction_per_round"}),
        "terrain_idx": (np.arange(len(terrains), dtype=np.int32), {"labels": list(terrains)}),
        "seasonal_amplitude": (amps, {"units": "fraction"}),
        "rel_mode_idx": (np.arange(2, dtype=np.int32), {"labels": ["zero", "legacy_random"]}),
        "seed_8": (np.arange(8, dtype=np.int32), {}),
        "seed_12": (np.arange(12, dtype=np.int32), {}),
        "checkpoint_round": (np.array([c for c in CHECKPOINT_ROUNDS if c <= rounds], dtype=np.int32), {"units": "rounds"}),
    }
    h5_path = OUT_DIR / "stage2_economy_ecology.h5"
    save_h5_with_scales(h5_path, arrays, axes, dmeta, {"stage": "stage2_v2", "rounds": rounds})

    metrics = {
        "combat_mean_survival": round(float(np.mean(arrays["combat/survived"])), 4),
        "combat_ac0_rt0_atk": round(float(np.mean(arrays["combat/tail_attack_rate"][0, 0])), 4),
        "combat_ac8_rt80_atk": round(float(np.mean(arrays["combat/tail_attack_rate"][4, 4])), 4),
        "trade_spoil0_cargo": round(float(np.mean(arrays["trade/tail_cargo"][:, 0, :])), 4),
        "trade_spoil15_cargo": round(float(np.mean(arrays["trade/tail_cargo"][:, 2, :])), 4),
        "trade_max_syn_to_harv": round(float(np.max(np.mean(arrays["trade/synergy_to_harvest"], axis=2))), 4),
        "ecology_mean_survival": round(float(np.mean(arrays["ecology/survived"])), 4),
        "zero_rel_neg_max": round(float(np.max(arrays["memory/ts_rel_neg"][0])), 6),
        "zero_rel_tanh_r0": round(float(np.mean(arrays["memory/ts_rel_tanh"][0, :, 0])), 4),
        "zero_rel_tanh_r100": round(float(np.mean(arrays["memory/ts_rel_tanh"][0, :, 7])), 4),
        "legacy_rel_tanh_r0": round(float(np.mean(arrays["memory/ts_rel_tanh"][1, :, 0])), 4),
        "legacy_rel_tanh_r100": round(float(np.mean(arrays["memory/ts_rel_tanh"][1, :, 7])), 4),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


# ── Stage 3: Team Colors, Exact Sight, Parochialism & Coexistence (F-09) ───────

def run_stage3(workers: int) -> None:
    rounds = 250
    base = {"land_shape": (24, 24), "init_member_num": 36, "free_genome_bounds": True}

    print("[1/3] stage3A_sight_x_influence (2 color_visible x 5 alpha x 12 seeds)", flush=True)
    alphas = np.array([0.0, 0.01, 0.05, 0.15, 0.30], dtype=np.float64)
    seeds_a = list(range(500, 512))
    tasks_3a = []
    for vi, cv in enumerate((False, True)):
        for ai, al in enumerate(alphas):
            for si, sd in enumerate(seeds_a):
                tasks_3a.append(((vi, ai, si), {**base, "color_visible": cv, "parameter_influence": float(al), "random_seed": sd}, None, rounds, False, False, True))
    res_3a = _run_pool(tasks_3a, workers, "stage3A_sight_x_influence")

    print("[2/3] stage3B_adopt_prob_x_birth_mode (5 adopt_prob x 2 birth_mode x 12 seeds)", flush=True)
    adopt_probs = np.array([0.0, 0.10, 0.30, 0.60, 1.00], dtype=np.float64)
    birth_modes = ("random_parent", "majority_parent")
    seeds_b = list(range(520, 532))
    tasks_3b = []
    for pi, ap in enumerate(adopt_probs):
        for bi, bm in enumerate(birth_modes):
            for si, sd in enumerate(seeds_b):
                tasks_3b.append(((pi, bi, si), {**base, "color_adopt_prob": float(ap), "birth_color_mode": bm, "random_seed": sd}, None, rounds, False, False, True))
    res_3b = _run_pool(tasks_3b, workers, "stage3B_adopt_prob_x_birth_mode")

    print("[3/3] stage3C_schism_x_inertia (2 fresh_schism x 4 inertia x 10 seeds)", flush=True)
    inertias = np.array([0.0, 0.5, 1.5, 3.0], dtype=np.float64)
    seeds_c = list(range(540, 550))
    tasks_3c = []
    for fi, fs in enumerate((False, True)):
        for ii, iner in enumerate(inertias):
            for si, sd in enumerate(seeds_c):
                tasks_3c.append(((fi, ii, si), {**base, "fresh_schism_color": fs, "color_inertia": float(iner), "random_seed": sd}, None, rounds, False, False, True))
    res_3c = _run_pool(tasks_3c, workers, "stage3C_schism_x_inertia")

    arrays: Dict[str, np.ndarray] = {}
    dmeta: Dict[str, Dict[str, Any]] = {}
    color_keys = (
        "survived", "tail_pop", "tail_dom_color", "tail_color_groups", "tail_color_entropy",
        "tail_color_evenness", "parochialism", "tail_attack_rate", "tail_benefit_rate",
        "cum_schisms", "cum_color_changes", "stranger_v21_r0", "stranger_v21_end",
        "cross_births", "strict_diff_births", "larger_parent_picks",
        "atk_same", "atk_diff", "off_same", "off_diff",
    )
    for k in color_keys:
        arr = np.zeros((2, len(alphas), len(seeds_a)), dtype=np.float64)
        for vi in range(2):
            for ai in range(len(alphas)):
                for si in range(len(seeds_a)):
                    arr[vi, ai, si] = res_3a[(vi, ai, si)][k]
        arrays[f"sight/{k}"] = arr
        dmeta[f"sight/{k}"] = {"axes": ["color_visible_idx", "parameter_influence", "seed_12"]}

        arr_b = np.zeros((len(adopt_probs), 2, len(seeds_b)), dtype=np.float64)
        for pi in range(len(adopt_probs)):
            for bi in range(2):
                for si in range(len(seeds_b)):
                    arr_b[pi, bi, si] = res_3b[(pi, bi, si)][k]
        arrays[f"adopt/{k}"] = arr_b
        dmeta[f"adopt/{k}"] = {"axes": ["color_adopt_prob", "birth_mode_idx", "seed_12"]}

        arr_c = np.zeros((2, len(inertias), len(seeds_c)), dtype=np.float64)
        for fi in range(2):
            for ii in range(len(inertias)):
                for si in range(len(seeds_c)):
                    arr_c[fi, ii, si] = res_3c[(fi, ii, si)][k]
        arrays[f"schism/{k}"] = arr_c
        dmeta[f"schism/{k}"] = {"axes": ["fresh_schism_idx", "color_inertia", "seed_10"]}

    axes = {
        "color_visible_idx": (np.arange(2, dtype=np.int32), {"labels": ["color_blind", "color_visible"]}),
        "parameter_influence": (alphas, {"units": "weight"}),
        "color_adopt_prob": (adopt_probs, {"units": "probability"}),
        "birth_mode_idx": (np.arange(2, dtype=np.int32), {"labels": list(birth_modes)}),
        "fresh_schism_idx": (np.arange(2, dtype=np.int32), {"labels": ["no_fresh_schism", "fresh_schism"]}),
        "color_inertia": (inertias, {"units": "multiplier"}),
        "seed_12": (np.arange(12, dtype=np.int32), {}),
        "seed_10": (np.arange(10, dtype=np.int32), {}),
    }
    h5_path = OUT_DIR / "stage3_colors_coexistence.h5"
    save_h5_with_scales(h5_path, arrays, axes, dmeta, {"stage": "stage3_v2", "rounds": rounds})

    # Compute pooled cross-color birth fraction under random_parent vs majority_parent
    rp_strict = float(np.sum(arrays["adopt/strict_diff_births"][:, 0, :]))
    rp_large = float(np.sum(arrays["adopt/larger_parent_picks"][:, 0, :]))
    mp_strict = float(np.sum(arrays["adopt/strict_diff_births"][:, 1, :]))
    mp_large = float(np.sum(arrays["adopt/larger_parent_picks"][:, 1, :]))

    metrics = {
        "stranger_v21_visible_r0": round(float(np.mean(arrays["sight/stranger_v21_r0"][1])), 6),
        "blind_dom_color": round(float(np.mean(arrays["sight/tail_dom_color"][0])), 4),
        "visible_dom_color": round(float(np.mean(arrays["sight/tail_dom_color"][1])), 4),
        "blind_parochialism": round(float(np.mean(arrays["sight/parochialism"][0])), 4),
        "visible_parochialism": round(float(np.mean(arrays["sight/parochialism"][1])), 4),
        "adopt0_random_dom_color": round(float(np.mean(arrays["adopt/tail_dom_color"][0, 0])), 4),
        "adopt1_random_dom_color": round(float(np.mean(arrays["adopt/tail_dom_color"][4, 0])), 4),
        "adopt0_random_groups": round(float(np.mean(arrays["adopt/tail_color_groups"][0, 0])), 4),
        "adopt1_random_groups": round(float(np.mean(arrays["adopt/tail_color_groups"][4, 0])), 4),
        "random_parent_larger_share": round(rp_large / max(1.0, rp_strict), 4),
        "majority_parent_larger_share": round(mp_large / max(1.0, mp_strict), 4),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


# ── Stage 4: Pure Natural Selection on 5x23 Genomes (F-10) ────────────────────

def run_stage4(workers: int) -> None:
    rounds = 300
    seeds = list(range(600, 616))
    print("[1/1] stage4_pure_selection (6 mutation/bounds modes x 16 seeds x 300 rounds)", flush=True)
    mode_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("no_mutation", {"free_genome_bounds": True, "mutation_mode": "sparse_gaussian", "mutation_rate": 0.0, "mutation_sigma": 0.0}),
        ("sparse_s04", {"free_genome_bounds": True, "mutation_mode": "sparse_gaussian", "mutation_rate": 0.20, "mutation_sigma": 0.04}),
        ("sparse_s08", {"free_genome_bounds": True, "mutation_mode": "sparse_gaussian", "mutation_rate": 0.20, "mutation_sigma": 0.08}),
        ("sparse_s15", {"free_genome_bounds": True, "mutation_mode": "sparse_gaussian", "mutation_rate": 0.20, "mutation_sigma": 0.15}),
        ("legacy_uniform", {"free_genome_bounds": True, "mutation_mode": "legacy_uniform"}),
        ("sign_locked_s08", {"free_genome_bounds": False, "mutation_mode": "sparse_gaussian", "mutation_rate": 0.20, "mutation_sigma": 0.08}),
    ]
    tasks = []
    for mi, (mname, kw) in enumerate(mode_specs):
        for si, sd in enumerate(seeds):
            d = {"learning_mode": "none", "random_seed": sd, **kw}
            tasks.append(((mi, si), d, "modern", rounds, True, False, False))
    res = _run_pool(tasks, workers, "stage4_pure_selection")

    n_m = len(mode_specs)
    n_s = len(seeds)
    n_act = len(Member._DECISION_NAMES)
    n_in = len(Member._DECISION_INPUT_NAMES)

    arrays: Dict[str, np.ndarray] = {}
    dmeta: Dict[str, Dict[str, Any]] = {}
    for k in ("survived", "end_pop", "tail_pop", "tail_mean_gen", "end_prod_mean", "tail_attack_rate", "tail_benefit_rate", "tail_clear_density", "tail_dom_color", "parochialism"):
        arr = np.zeros((n_m, n_s), dtype=np.float64)
        for mi in range(n_m):
            for si in range(n_s):
                arr[mi, si] = res[(mi, si)][k]
        arrays[f"results/{k}"] = arr
        dmeta[f"results/{k}"] = {"axes": ["mode_idx", "seed_16"]}

    for gk in ("init_innate", "end_innate", "end_innate_std"):
        arr = np.zeros((n_m, n_s, n_act, n_in), dtype=np.float64)
        for mi in range(n_m):
            for si in range(n_s):
                arr[mi, si, :, :] = res[(mi, si)][gk]
        arrays[f"genes/{gk}"] = arr
        dmeta[f"genes/{gk}"] = {"axes": ["mode_idx", "seed_16", "action_idx", "input_idx"]}

    axes = {
        "mode_idx": (np.arange(n_m, dtype=np.int32), {"labels": [x[0] for x in mode_specs]}),
        "seed_16": (np.array(seeds, dtype=np.int32), {}),
        "action_idx": (np.arange(n_act, dtype=np.int32), {"labels": list(Member._DECISION_NAMES)}),
        "input_idx": (np.arange(n_in, dtype=np.int32), {"labels": list(Member._DECISION_INPUT_NAMES)}),
    }
    h5_path = OUT_DIR / "stage4_pure_selection.h5"
    save_h5_with_scales(h5_path, arrays, axes, dmeta, {"stage": "stage4_v2", "rounds": rounds})

    # Compute pooled sparse_gaussian (modes 1,2,3) t-stats across surviving runs
    deltas = []
    for mi in (1, 2, 3):
        for si in range(n_s):
            if arrays["results/survived"][mi, si] > 0.5:
                deltas.append(arrays["genes/end_innate"][mi, si] - arrays["genes/init_innate"][mi, si])
    deltas_arr = np.stack(deltas, axis=0) if deltas else np.zeros((1, n_act, n_in))
    mean_d = np.mean(deltas_arr, axis=0)
    se_d = np.std(deltas_arr, axis=0, ddof=1) / math.sqrt(max(1, deltas_arr.shape[0])) if deltas_arr.shape[0] > 1 else np.ones((n_act, n_in))
    t_stats = np.divide(mean_d, se_d, out=np.zeros_like(mean_d), where=se_d > 1e-12)
    max_t_idx = np.unravel_index(int(np.argmax(np.abs(t_stats))), t_stats.shape)
    metrics = {
        "sparse_pooled_survivors": int(deltas_arr.shape[0]),
        "sparse_s08_survival": round(float(np.mean(arrays["results/survived"][2])), 4),
        "no_mut_survival": round(float(np.mean(arrays["results/survived"][0])), 4),
        "legacy_unif_survival": round(float(np.mean(arrays["results/survived"][4])), 4),
        "sparse_s08_gene_std": round(float(np.mean(arrays["genes/end_innate_std"][2][arrays["results/survived"][2] > 0.5])), 4),
        "legacy_unif_gene_std": round(float(np.mean(arrays["genes/end_innate_std"][4][arrays["results/survived"][4] > 0.5])), 4),
        "sparse_s08_prod_mean": round(float(np.mean(arrays["results/end_prod_mean"][2][arrays["results/survived"][2] > 0.5])), 4),
        "max_abs_t_stat": round(float(np.abs(t_stats[max_t_idx])), 3),
        "top_gene_delta": round(float(mean_d[max_t_idx]), 4),
        "n_genes_abs_t_gt_4": int(np.sum(np.abs(t_stats) > 4.0)),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


# ── Stage 5: Clean Within-Lifetime Learning Modes & Round-1 Identity (F-11) ───

def run_stage5(workers: int) -> None:
    rounds = 300
    seeds = list(range(700, 716))
    print("[1/2] stage5A_clean_learning (5 learning modes x 16 seeds x 300 rounds)", flush=True)
    mode_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("none", {"learning_mode": "none", "learning_heuristics": False}),
        ("baldwin_clean", {"learning_mode": "baldwin", "learning_heuristics": False}),
        ("lamarckian_clean", {"learning_mode": "lamarckian", "learning_heuristics": False}),
        ("baldwin_heuristics", {"learning_mode": "baldwin", "learning_heuristics": True}),
        ("lamarckian_heuristics", {"learning_mode": "lamarckian", "learning_heuristics": True}),
    ]
    tasks = []
    for mi, (mname, kw) in enumerate(mode_specs):
        for si, sd in enumerate(seeds):
            tasks.append(((mi, si), {"random_seed": sd, **kw}, "modern", rounds, True, False, False))
    res = _run_pool(tasks, workers, "stage5A_clean_learning")

    print("[2/2] stage5B_round1_paired_probe (20 seeds x 4 modes)", flush=True)
    r1_modes = ("none", "baldwin_clean", "lamarckian_clean", "baldwin_heuristics")
    r1_atk = np.zeros((4, 20), dtype=np.float64)
    r1_ben = np.zeros((4, 20), dtype=np.float64)
    r1_clr = np.zeros((4, 20), dtype=np.float64)
    for si in range(20):
        sd = 800 + si
        for mi, (lm, lh) in enumerate([("none", False), ("baldwin", False), ("lamarckian", False), ("baldwin", True)]):
            cfg = SimulationConfig.preset("modern", random_seed=sd, learning_mode=lm, learning_heuristics=lh)
            eng = Engine(config=cfg)
            s = eng.step()
            r1_atk[mi, si] = float(s["attack_rate"])
            r1_ben[mi, si] = float(s["benefit_rate"])
            r1_clr[mi, si] = float(s["clear_density"])

    n_m = len(mode_specs)
    n_s = len(seeds)
    n_act = len(Member._DECISION_NAMES)
    n_in = len(Member._DECISION_INPUT_NAMES)

    arrays: Dict[str, np.ndarray] = {}
    dmeta: Dict[str, Dict[str, Any]] = {}
    for k in ("survived", "end_pop", "tail_pop", "tail_mean_gen", "tail_attack_rate", "tail_benefit_rate", "tail_clear_density", "tail_dom_color", "end_prod_mean", "parochialism"):
        arr = np.zeros((n_m, n_s), dtype=np.float64)
        for mi in range(n_m):
            for si in range(n_s):
                arr[mi, si] = res[(mi, si)][k]
        arrays[f"results/{k}"] = arr
        dmeta[f"results/{k}"] = {"axes": ["learn_mode_idx", "seed_16"]}

    for gk in ("init_innate", "end_innate", "end_learned"):
        arr = np.zeros((n_m, n_s, n_act, n_in), dtype=np.float64)
        for mi in range(n_m):
            for si in range(n_s):
                arr[mi, si, :, :] = res[(mi, si)][gk]
        arrays[f"genes/{gk}"] = arr
        dmeta[f"genes/{gk}"] = {"axes": ["learn_mode_idx", "seed_16", "action_idx", "input_idx"]}

    arrays["round1/attack_rate"] = r1_atk
    arrays["round1/benefit_rate"] = r1_ben
    arrays["round1/clear_density"] = r1_clr
    for k in ("round1/attack_rate", "round1/benefit_rate", "round1/clear_density"):
        dmeta[k] = {"axes": ["r1_mode_idx", "seed_20"]}

    axes = {
        "learn_mode_idx": (np.arange(n_m, dtype=np.int32), {"labels": [x[0] for x in mode_specs]}),
        "seed_16": (np.array(seeds, dtype=np.int32), {}),
        "action_idx": (np.arange(n_act, dtype=np.int32), {"labels": list(Member._DECISION_NAMES)}),
        "input_idx": (np.arange(n_in, dtype=np.int32), {"labels": list(Member._DECISION_INPUT_NAMES)}),
        "r1_mode_idx": (np.arange(4, dtype=np.int32), {"labels": list(r1_modes)}),
        "seed_20": (np.arange(20, dtype=np.int32), {}),
    }
    h5_path = OUT_DIR / "stage5_clean_learning.h5"
    save_h5_with_scales(h5_path, arrays, axes, dmeta, {"stage": "stage5_v2", "rounds": rounds})

    # Signed L2 norm of learned_params["clear"] (action idx 3) for surviving baldwin/lamarckian
    def _signed_l2(mode_i: int, act_i: int) -> float:
        surv_mask = arrays["results/survived"][mode_i] > 0.5
        if not np.any(surv_mask):
            return 0.0
        vecs = arrays["genes/end_learned"][mode_i, surv_mask, act_i, :]
        norms = np.linalg.norm(vecs, axis=1)
        signs = np.sign(np.mean(vecs, axis=1))
        return float(np.mean(signs * norms))

    clean_r1_max_diff = float(
        max(
            np.max(np.abs(r1_ben[1] - r1_ben[0])),
            np.max(np.abs(r1_ben[2] - r1_ben[0])),
            np.max(np.abs(r1_atk[1] - r1_atk[0])),
            np.max(np.abs(r1_atk[2] - r1_atk[0])),
        )
    )
    heur_r1_ben_shift_pct = float(100.0 * (np.mean(r1_ben[3]) - np.mean(r1_ben[0])) / max(1e-9, np.mean(r1_ben[0])))
    metrics = {
        "none_survival": round(float(np.mean(arrays["results/survived"][0])), 4),
        "baldwin_clean_survival": round(float(np.mean(arrays["results/survived"][1])), 4),
        "lamarckian_clean_survival": round(float(np.mean(arrays["results/survived"][2])), 4),
        "baldwin_heur_survival": round(float(np.mean(arrays["results/survived"][3])), 4),
        "lamarckian_heur_survival": round(float(np.mean(arrays["results/survived"][4])), 4),
        "baldwin_clean_clear_signed_l2": round(_signed_l2(1, 3), 4),
        "lamarckian_clean_clear_signed_l2": round(_signed_l2(2, 3), 4),
        "clean_round1_max_abs_diff": round(clean_r1_max_diff, 8),
        "heuristics_round1_ben_shift_pct": round(heur_r1_ben_shift_pct, 2),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


# ── Stage 6: Compute Scaling & Large-Map Thermodynamics up to 50x50 (F-12) ────

def run_stage6(workers: int) -> None:
    rounds = 200
    grid_sizes = np.array([12, 15, 20, 24, 32, 40, 50], dtype=np.int32)
    init_pops = np.array([max(4, int(round(L * L / 16.0))) for L in grid_sizes], dtype=np.int32)
    regimes = ("flat_baseline", "modern_oases")
    seeds = list(range(900, 908))
    print("[1/1] stage6_scaling_v2 (2 regimes x 7 sizes 12..50 x 8 seeds x 200 rounds)", flush=True)

    tasks = []
    for ri, reg in enumerate(regimes):
        for li, (L, N0) in enumerate(zip(grid_sizes, init_pops)):
            for si, sd in enumerate(seeds):
                kw = {"land_shape": (int(L), int(L)), "init_member_num": int(N0), "random_seed": sd}
                if reg == "flat_baseline":
                    kw["free_genome_bounds"] = True
                    tasks.append(((ri, li, si), kw, None, rounds, False, True, False))
                else:
                    tasks.append(((ri, li, si), kw, "modern", rounds, False, True, False))
    res = _run_pool(tasks, workers, "stage6_scaling_v2")

    n_r = len(regimes)
    n_l = len(grid_sizes)
    n_s = len(seeds)
    arrays: Dict[str, np.ndarray] = {}
    dmeta: Dict[str, Dict[str, Any]] = {}
    for k in (
        "survived", "end_round", "end_pop", "max_pop", "tail_pop", "elapsed_s",
        "mean_step_ms", "p90_step_ms", "total_rebuilds", "max_nb_blocked",
        "tail_clear_density", "tail_giant_share", "tail_dom_color", "tail_color_groups",
        "tail_color_entropy", "tail_attack_rate", "tail_benefit_rate", "parochialism",
    ):
        arr = np.zeros((n_r, n_l, n_s), dtype=np.float64)
        for ri in range(n_r):
            for li in range(n_l):
                for si in range(n_s):
                    arr[ri, li, si] = res[(ri, li, si)][k]
        arrays[f"scaling/{k}"] = arr
        dmeta[f"scaling/{k}"] = {"axes": ["regime_idx", "grid_size", "seed_8"]}

    # Concatenate per-step (pop, step_ms, rebuilds) samples for exact power-law fit
    all_pops = []
    all_ms = []
    all_rb = []
    for key, r in res.items():
        all_pops.append(r["step_pops"])
        all_ms.append(r["step_times_ms"])
        all_rb.append(r["step_rebuilds"])
    cat_pops = np.concatenate(all_pops) if all_pops else np.zeros(1)
    cat_ms = np.concatenate(all_ms) if all_ms else np.zeros(1)
    cat_rb = np.concatenate(all_rb) if all_rb else np.zeros(1)
    arrays["samples/pop"] = cat_pops
    arrays["samples/step_ms"] = cat_ms
    arrays["samples/rebuilds"] = cat_rb
    for k in ("samples/pop", "samples/step_ms", "samples/rebuilds"):
        dmeta[k] = {"axes": ["sample_idx"]}

    axes = {
        "regime_idx": (np.arange(n_r, dtype=np.int32), {"labels": list(regimes)}),
        "grid_size": (grid_sizes, {"units": "tiles_per_side"}),
        "seed_8": (np.arange(n_s, dtype=np.int32), {}),
        "sample_idx": (np.arange(cat_pops.size, dtype=np.int32), {}),
    }
    h5_path = OUT_DIR / "stage6_scaling_v2.h5"
    save_h5_with_scales(h5_path, arrays, axes, dmeta, {"stage": "stage6_v2", "rounds": rounds, "init_pops": init_pops.tolist()})

    # Power-law fit T_step ~ N^beta for N >= 15
    mask = (cat_pops >= 15) & (cat_ms > 0)
    beta = float(np.polyfit(np.log(cat_pops[mask]), np.log(cat_ms[mask]), 1)[0]) if np.sum(mask) > 10 else 0.0
    l40_ms = float(np.mean(arrays["scaling/mean_step_ms"][:, 5, :]))
    l50_ms = float(np.mean(arrays["scaling/mean_step_ms"][:, 6, :]))
    l40_rb = float(np.mean(arrays["scaling/total_rebuilds"][:, 5, :]))
    l50_rb = float(np.mean(arrays["scaling/total_rebuilds"][:, 6, :]))
    l50_surv = float(np.mean(arrays["scaling/survived"][:, 6, :]))
    l50_groups = float(np.mean(arrays["scaling/tail_color_groups"][:, 6, :]))
    l50_dom = float(np.mean(arrays["scaling/tail_dom_color"][:, 6, :]))
    metrics = {
        "latency_power_exponent": round(beta, 4),
        "L40_mean_step_ms": round(l40_ms, 2),
        "L50_mean_step_ms": round(l50_ms, 2),
        "L40_fps": round(1000.0 / max(1e-6, l40_ms), 2),
        "L50_fps": round(1000.0 / max(1e-6, l50_ms), 2),
        "L40_rebuilds_per_200r": round(l40_rb, 2),
        "L50_rebuilds_per_200r": round(l50_rb, 2),
        "L50_max_nb_blocked": round(float(np.max(arrays["scaling/max_nb_blocked"][:, 6, :])), 1),
        "L50_survival": round(l50_surv, 4),
        "L50_color_groups": round(l50_groups, 2),
        "L50_dom_color": round(l50_dom, 4),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-fix v2 foundational sweeps for Evolutionary Leviathan.")
    parser.add_argument("--stage", required=True, choices=["stage1", "stage2", "stage3", "stage4", "stage5", "stage6"])
    parser.add_argument("--workers", type=int, default=min(14, max(2, (os.cpu_count() or 4) - 2)))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dispatch = {
        "stage1": run_stage1,
        "stage2": run_stage2,
        "stage3": run_stage3,
        "stage4": run_stage4,
        "stage5": run_stage5,
        "stage6": run_stage6,
    }
    dispatch[args.stage](args.workers)


if __name__ == "__main__":
    main()
