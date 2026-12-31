#!/usr/bin/env python3
"""Q-02 Study: Mind-nudging gifts, gene-norm collapse, falsebeard impostors, and schism avalanches.

Runs four linked multi-scale experiments with paired color-blind controls (per F-09):
  - Stage 2A-SignLocked (L=32, free_genome_bounds=False): alpha in [0, 1] x color_adopt_prob
    ({0.30, 0.60, 0.90}) x color_visible ({True, False}) x 8 seeds x 300 rounds, measuring
    S_max/N, N_eff, color-policy R^2 & MI, falsebeard load, true tag parochialism
    Delta_Pi = Pi_vis - Pi_blind, Schelling segregation, leadership half-life, gene L2 norm,
    and full schism avalanche size events Delta_S.
  - Stage 2A-FreeBounds (L=32, free_genome_bounds=True): alpha in [0, 1] x color_visible x
    8 seeds x 300 rounds (adopt_prob=0.60), isolating convex-averaging gene-norm contraction
    and the intermediate-alpha extinction valley vs alpha=1.0 cloning rescue.
  - Stage 2A-L44 (L=44, free_genome_bounds=False): finite-size verification across alpha x
    color_visible x 6 seeds x 300 rounds (adopt_prob=0.45).
  - Stage 2B-Trojan (L=32, free_genome_bounds=False): Trojan betrayer invasion stress test
    across alpha x fresh_schism_color x 16 seeds.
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


# ── Chromodynamics Observables ───────────────────────────────────────────────


def measure_chromodynamics(island: Any) -> Dict[str, float]:
    """Compute coalition diversity, color-policy R^2 & MI, falsebeard load, gene L2 norm, and Schelling seg."""
    members = island.current_members
    n = len(members)
    if n < 3:
        return {
            "S_max_share": np.nan,
            "N_eff": np.nan,
            "n_teams": 0.0,
            "color_policy_r2": np.nan,
            "color_policy_mi": np.nan,
            "falsebeard_load": np.nan,
            "schelling_seg": np.nan,
            "mean_gene_l2": np.nan,
        }

    coal_ids = np.array([int(m.coalition_id) for m in members], dtype=np.int64)
    uniq, counts = np.unique(coal_ids, return_counts=True)
    probs = counts.astype(np.float64) / float(n)
    s_max = float(np.max(probs))
    ent = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    n_eff = float(math.exp(ent))

    P = np.empty((n, 5), dtype=np.float64)
    norms = np.empty(n, dtype=np.float64)
    for i, m in enumerate(members):
        b = m.personality_bars()
        P[i, 0] = b["aggression"]
        P[i, 1] = b["generosity"]
        P[i, 2] = b["open_borders"]
        P[i, 3] = b["land_sharing"]
        P[i, 4] = b["family"]
        norms[i] = float(np.linalg.norm(m.genome_vector()))
    mean_gene_l2 = float(np.mean(norms))

    tot_var = float(np.sum(np.var(P, axis=0)))
    if tot_var > 1e-12 and uniq.size >= 2:
        grand_mean = np.mean(P, axis=0)
        ss_between = 0.0
        for cid, cnt in zip(uniq, counts):
            mask = coal_ids == cid
            diff = np.mean(P[mask], axis=0) - grand_mean
            ss_between += float(cnt) * float(np.dot(diff, diff))
        r2 = float(np.clip(ss_between / (n * tot_var), 0.0, 1.0))
    else:
        r2 = 0.0

    med_agg = float(np.median(P[:, 0]))
    med_gen = float(np.median(P[:, 1]))
    beh_bin = (P[:, 0] > med_agg).astype(np.int32) * 2 + (P[:, 1] > med_gen).astype(np.int32)
    mi = 0.0
    p_b = np.bincount(beh_bin, minlength=4).astype(np.float64) / float(n)
    for cid, cnt in zip(uniq, counts):
        p_c = float(cnt) / float(n)
        mask = coal_ids == cid
        joint = np.bincount(beh_bin[mask], minlength=4).astype(np.float64) / float(n)
        for b_i in range(4):
            if joint[b_i] > 0.0 and p_b[b_i] > 0.0:
                mi += float(joint[b_i] * math.log(joint[b_i] / (p_c * p_b[b_i])))

    # Falsebeard load: members inside cooperative coalitions (size >= 3, mean gen > mean agg)
    # whose own aggression > generosity
    coop_members = 0
    falsebeards = 0
    for cid, cnt in zip(uniq, counts):
        if cnt < 3:
            continue
        mask = coal_ids == cid
        if float(np.mean(P[mask, 1])) > float(np.mean(P[mask, 0])):
            coop_members += int(cnt)
            falsebeards += int(np.sum(P[mask, 0] > P[mask, 1]))
    falsebeard_load = float(falsebeards / coop_members) if coop_members > 0 else np.nan

    # Schelling border segregation on inter-owner adjacent tiles
    owner = island.land.owner
    h, w = island.land.shape
    cgrid = np.full((h, w), -1, dtype=np.int64)
    for r in range(h):
        for c in range(w):
            m = owner[r, c]
            if m is not None:
                cgrid[r, c] = int(m.coalition_id)

    same_team_edges = 0
    total_inter_owner_edges = 0
    for dr, dc in ((0, 1), (1, 0)):
        o_shift = np.roll(owner, shift=-dr, axis=0) if dr else np.roll(owner, shift=-dc, axis=1)
        c_shift = np.roll(cgrid, shift=-dr, axis=0) if dr else np.roll(cgrid, shift=-dc, axis=1)
        for r in range(h):
            for c in range(w):
                m1 = owner[r, c]
                m2 = o_shift[r, c]
                if m1 is not None and m2 is not None and m1 is not m2:
                    total_inter_owner_edges += 1
                    if cgrid[r, c] == c_shift[r, c]:
                        same_team_edges += 1

    rand_same = float(np.sum(probs * probs))
    if total_inter_owner_edges > 0 and (1.0 - rand_same) > 1e-6:
        obs_same = float(same_team_edges / total_inter_owner_edges)
        schelling = float((obs_same - rand_same) / (1.0 - rand_same))
    else:
        schelling = np.nan

    return {
        "S_max_share": s_max,
        "N_eff": n_eff,
        "n_teams": float(uniq.size),
        "color_policy_r2": r2,
        "color_policy_mi": mi,
        "falsebeard_load": falsebeard_load,
        "schelling_seg": schelling,
        "mean_gene_l2": mean_gene_l2,
    }


def _compute_parochialism_counts(island: Any) -> Tuple[int, int, int, int, int, int, int, int]:
    """Return (off_same, off_diff, atk_same, atk_diff, pair_same, pair_diff, schism_ev, color_flips).
    Uses exact event key `'type'` from `island.last_round_events`!
    """
    members = island.current_members
    id_map = {m.id: m for m in members}
    off_same = off_diff = atk_same = atk_diff = schism_ev = color_flips = 0
    for ev in island.last_round_events:
        ev_type = ev.get("type")
        sc = bool(ev.get("same_color", False))
        if ev_type == "offer":
            if sc:
                off_same += 1
            else:
                off_diff += 1
        elif ev_type == "attack":
            if sc:
                atk_same += 1
            else:
                atk_diff += 1
        elif ev_type == "schism":
            schism_ev += 1
        elif ev_type == "color_change":
            color_flips += 1

    pair_same = pair_diff = 0
    for m in members:
        c1 = int(m.coalition_id)
        for nb_id in m.current_clear_list + m.current_self_blocked_list:
            other = id_map.get(nb_id)
            if other is not None:
                if int(other.coalition_id) == c1:
                    pair_same += 1
                else:
                    pair_diff += 1
    return off_same, off_diff, atk_same, atk_diff, pair_same, pair_diff, schism_ev, color_flips


# ── Worker Functions ─────────────────────────────────────────────────────────


def _worker_stage2a(
    task: Tuple[int, int, int, int, int, float, float, bool, bool, int]
) -> Tuple[int, int, int, int, Dict[str, Any]]:
    """Run one Stage 2A chromodynamics trial."""
    ai, pi, vi, si, L, alpha, adopt_p, color_vis, free_bounds, rounds = task
    N0 = (L // 4) ** 2
    cfg = SimulationConfig.preset(
        "modern",
        land_shape=(L, L),
        init_member_num=N0,
        random_seed=41000 + L * 100 + (10000 if free_bounds else 0) + ai * 200 + pi * 40 + si,
        parameter_influence=float(alpha),
        color_adopt_prob=float(adopt_p),
        color_visible=bool(color_vis),
        fresh_schism_color=True,
        free_genome_bounds=bool(free_bounds),
        learning_mode="none",
    )
    eng = Engine(config=cfg)
    isl = eng.island

    samples: List[Dict[str, float]] = []
    tot_off_s = tot_off_d = tot_atk_s = tot_atk_d = 0
    tot_p_s = tot_p_d = tot_schisms = tot_flips = 0
    early_gene_l2 = np.nan

    prev_sizes: Dict[int, int] = {}
    schism_drops: List[int] = []
    leader_runs: List[int] = []
    cur_leader = -1
    cur_streak = 0

    for r in range(1, rounds + 1):
        if isl.current_member_num <= 2:
            break
        eng.step()

        if r == 30 and isl.current_member_num > 2:
            early_gene_l2 = float(np.mean([np.linalg.norm(m.genome_vector()) for m in isl.current_members]))

        cur_sizes: Dict[int, int] = {}
        for m in isl.current_members:
            cid = int(m.coalition_id)
            cur_sizes[cid] = cur_sizes.get(cid, 0) + 1

        if cur_sizes:
            top_cid = max(cur_sizes, key=cur_sizes.get)
            if top_cid == cur_leader:
                cur_streak += 1
            else:
                if cur_streak > 0:
                    leader_runs.append(cur_streak)
                cur_leader = top_cid
                cur_streak = 1

        os_, od_, as_, ad_, ps_, pd_, sch_, fl_ = _compute_parochialism_counts(isl)
        if r >= 50:
            tot_off_s += os_
            tot_off_d += od_
            tot_atk_s += as_
            tot_atk_d += ad_
            tot_p_s += ps_
            tot_p_d += pd_
            tot_schisms += sch_
            tot_flips += fl_
            if sch_ > 0 and prev_sizes:
                for cid, old_s in prev_sizes.items():
                    new_s = cur_sizes.get(cid, 0)
                    if old_s >= 3 and old_s > new_s:
                        schism_drops.append(int(old_s - new_s))

        prev_sizes = cur_sizes

        if r >= 120 and r % 25 == 0 and isl.current_member_num > 2:
            samples.append(measure_chromodynamics(isl))

    if cur_streak > 0:
        leader_runs.append(cur_streak)

    survived = 1.0 if isl.current_member_num > 2 and isl.current_round >= rounds else 0.0

    if tot_p_s >= 20 and tot_p_d >= 20:
        p_off_s = tot_off_s / float(tot_p_s)
        p_off_d = tot_off_d / float(tot_p_d)
        p_atk_s = tot_atk_s / float(tot_p_s)
        p_atk_d = tot_atk_d / float(tot_p_d)
        pi_idx = float((p_off_s - p_off_d) + (p_atk_d - p_atk_s))
    else:
        pi_idx = np.nan

    def _agg(key: str) -> float:
        vals = [s[key] for s in samples if not math.isnan(s[key])]
        return float(np.mean(vals)) if vals else np.nan

    out = {
        "survived": survived,
        "end_round": float(isl.current_round),
        "end_pop": float(isl.current_member_num),
        "S_max_share": _agg("S_max_share"),
        "N_eff": _agg("N_eff"),
        "n_teams": _agg("n_teams"),
        "color_policy_r2": _agg("color_policy_r2"),
        "color_policy_mi": _agg("color_policy_mi"),
        "falsebeard_load": _agg("falsebeard_load"),
        "schelling_seg": _agg("schelling_seg"),
        "mean_gene_l2": _agg("mean_gene_l2"),
        "early_gene_l2": early_gene_l2,
        "parochialism_Pi": pi_idx,
        "leader_tenure": float(np.mean(leader_runs)) if leader_runs else np.nan,
        "schism_count": float(tot_schisms),
        "color_flip_count": float(tot_flips),
        "schism_drops": schism_drops,
    }
    return ai, pi, vi, si, out


def _worker_stage2b(
    task: Tuple[int, int, int, float, bool]
) -> Tuple[int, int, int, Dict[str, float]]:
    """Trojan impostor invasion stress test on established L=32 sign-locked multi-tribe worlds."""
    ai, fi, si, alpha, fresh_schism = task
    L = 32
    N0 = 64
    warmup = 100
    post_rounds = 180
    cfg = SimulationConfig.preset(
        "modern",
        land_shape=(L, L),
        init_member_num=N0,
        random_seed=51000 + si,
        parameter_influence=0.02,
        color_adopt_prob=0.45,
        color_visible=True,
        fresh_schism_color=bool(fresh_schism),
        free_genome_bounds=False,  # Sign-locked avoids norm-collapse confound
        learning_mode="none",
    )
    eng = Engine(config=cfg)
    isl = eng.island

    for _ in range(warmup):
        if isl.current_member_num <= 8:
            break
        eng.step()

    if isl.current_member_num <= 8:
        return ai, fi, si, {
            "valid_invasion": 0.0,
            "host_share_pre": np.nan,
            "host_share_post50": np.nan,
            "host_share_end": np.nan,
            "impostor_attack_delta": np.nan,
            "impostor_survived_50": np.nan,
            "post_schisms": np.nan,
        }

    isl.update_world_laws(parameter_influence=float(alpha), fresh_schism_color=bool(fresh_schism))

    sizes: Dict[int, List[Member]] = {}
    for m in isl.current_members:
        sizes.setdefault(int(m.coalition_id), []).append(m)
    host_cid = max(sizes, key=lambda c: len(sizes[c]))
    host_members = sizes[host_cid]
    host_rgb = host_members[0]._current_color.copy()
    host_share_pre = float(len(host_members) / max(1, isl.current_member_num))

    impostor_ids: List[int] = []
    init_impostor_atk: Dict[int, float] = {}
    empty_tiles = [
        (r, c)
        for r in range(L)
        for c in range(L)
        if isl.land[(r, c)] is None and bool(isl.land.passable[r, c])
    ]
    host_adj: List[Tuple[int, int]] = []
    for hm in host_members:
        host_adj.extend(isl.land.adjacent_empty_tiles(hm))
    candidates = list(dict.fromkeys(host_adj + empty_tiles))

    for idx_t in range(min(3, len(candidates))):
        r0, c0 = candidates[idx_t]
        before_ids = {m.id for m in isl.current_members}
        isl.apply_brush("drop_archetype", r0, c0, radius=1.0, archetype="trojan_betrayer")
        new_mems = [m for m in isl.current_members if m.id not in before_ids]
        if new_mems:
            imp = new_mems[0]
            imp.coalition_id = int(host_cid)
            imp._current_color = host_rgb.copy()
            imp.vitality = 85.0
            imp.cargo = 60.0
            impostor_ids.append(imp.id)
            init_impostor_atk[imp.id] = float(imp.personality_bars()["aggression"])

    if not impostor_ids:
        return ai, fi, si, {
            "valid_invasion": 0.0,
            "host_share_pre": host_share_pre,
            "host_share_post50": np.nan,
            "host_share_end": np.nan,
            "impostor_attack_delta": np.nan,
            "impostor_survived_50": np.nan,
            "post_schisms": np.nan,
        }

    host_share_post50 = np.nan
    impostor_surv_50 = 0.0
    atk_deltas: List[float] = []
    post_schisms = 0

    for pr in range(1, post_rounds + 1):
        if isl.current_member_num <= 2:
            break
        eng.step()
        post_schisms += sum(1 for ev in isl.last_round_events if ev.get("type") == "schism")
        if pr in (15, 30, 50):
            living_map = {m.id: m for m in isl.current_members}
            for iid in impostor_ids:
                if iid in living_map:
                    atk_deltas.append(
                        float(living_map[iid].personality_bars()["aggression"]) - init_impostor_atk[iid]
                    )
        if pr == 50:
            n_cur = max(1, isl.current_member_num)
            host_cnt = sum(1 for m in isl.current_members if int(m.coalition_id) == host_cid)
            host_share_post50 = float(host_cnt / n_cur)
            living_ids = {m.id for m in isl.current_members}
            impostor_surv_50 = float(sum(1 for iid in impostor_ids if iid in living_ids) / len(impostor_ids))

    n_end = max(1, isl.current_member_num)
    host_cnt_end = sum(1 for m in isl.current_members if int(m.coalition_id) == host_cid)
    host_share_end = float(host_cnt_end / n_end) if isl.current_member_num > 2 else 0.0

    return ai, fi, si, {
        "valid_invasion": 1.0,
        "host_share_pre": host_share_pre,
        "host_share_post50": host_share_post50,
        "host_share_end": host_share_end,
        "impostor_attack_delta": float(np.mean(atk_deltas)) if atk_deltas else np.nan,
        "impostor_survived_50": impostor_surv_50,
        "post_schisms": float(post_schisms),
    }


# ── Main Sweep Runner ────────────────────────────────────────────────────────


def run_local(workers: int, out_h5: Path) -> None:
    t_start = time.perf_counter()
    ctx = mp.get_context("spawn")

    alphas = [0.00, 0.01, 0.03, 0.08, 0.15, 0.30, 0.60, 1.00]
    adopt_probs = [0.30, 0.60, 0.90]
    vis_flags = [True, False]
    seeds_2a = 8
    rounds_2a = 300

    s2a_keys = [
        "survived", "end_round", "end_pop", "S_max_share", "N_eff", "n_teams",
        "color_policy_r2", "color_policy_mi", "falsebeard_load",
        "schelling_seg", "mean_gene_l2", "early_gene_l2", "parochialism_Pi",
        "leader_tenure", "schism_count", "color_flip_count",
    ]
    shape_sl = (len(alphas), len(adopt_probs), len(vis_flags), seeds_2a)
    s2a_sl = {f"s2a_sl_{k}": np.full(shape_sl, np.nan, dtype=np.float64) for k in s2a_keys}

    print(f"[1/4] Stage 2A-SignLocked L=32 ({len(alphas)*len(adopt_probs)*2*seeds_2a} runs, {workers} workers)", flush=True)
    tasks_sl = [
        (ai, pi, vi, si, 32, a_val, p_val, v_flag, False, rounds_2a)
        for ai, a_val in enumerate(alphas)
        for pi, p_val in enumerate(adopt_probs)
        for vi, v_flag in enumerate(vis_flags)
        for si in range(seeds_2a)
    ]
    avalanche_alpha_idx: List[int] = []
    avalanche_drops: List[int] = []
    done = 0
    with ctx.Pool(processes=workers) as pool:
        for ai, pi, vi, si, out in pool.imap_unordered(_worker_stage2a, tasks_sl):
            for k in s2a_keys:
                s2a_sl[f"s2a_sl_{k}"][ai, pi, vi, si] = out[k]
            if vi == 0:
                for d in out["schism_drops"]:
                    avalanche_alpha_idx.append(ai)
                    avalanche_drops.append(d)
            done += 1
            if done % 64 == 0 or done == len(tasks_sl):
                print(f"  Stage 2A-SignLocked progress: {done}/{len(tasks_sl)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Stage 2A-FreeBounds: isolates convex-averaging gene-norm contraction
    shape_fb = (len(alphas), len(vis_flags), seeds_2a)
    s2a_fb = {f"s2a_fb_{k}": np.full(shape_fb, np.nan, dtype=np.float64) for k in s2a_keys}
    print(f"[2/4] Stage 2A-FreeBounds L=32 norm-contraction test ({len(alphas)*2*seeds_2a} runs)", flush=True)
    tasks_fb = [
        (ai, 0, vi, si, 32, a_val, 0.60, v_flag, True, rounds_2a)
        for ai, a_val in enumerate(alphas)
        for vi, v_flag in enumerate(vis_flags)
        for si in range(seeds_2a)
    ]
    done = 0
    with ctx.Pool(processes=workers) as pool:
        for ai, _, vi, si, out in pool.imap_unordered(_worker_stage2a, tasks_fb):
            for k in s2a_keys:
                s2a_fb[f"s2a_fb_{k}"][ai, vi, si] = out[k]
            done += 1
            if done % 32 == 0 or done == len(tasks_fb):
                print(f"  Stage 2A-FreeBounds progress: {done}/{len(tasks_fb)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Stage 2A-L44: finite-size verification (sign-locked, adopt_prob=0.45)
    seeds_l44 = 6
    shape_l44 = (len(alphas), len(vis_flags), seeds_l44)
    s2a_l44 = {f"s2a_l44_{k}": np.full(shape_l44, np.nan, dtype=np.float64) for k in s2a_keys}
    print(f"[3/4] Stage 2A-L44 finite-size verification ({len(alphas)*2*seeds_l44} runs)", flush=True)
    tasks_l44 = [
        (ai, 0, vi, si, 44, a_val, 0.45, v_flag, False, rounds_2a)
        for ai, a_val in enumerate(alphas)
        for vi, v_flag in enumerate(vis_flags)
        for si in range(seeds_l44)
    ]
    done = 0
    with ctx.Pool(processes=workers) as pool:
        for ai, _, vi, si, out in pool.imap_unordered(_worker_stage2a, tasks_l44):
            for k in s2a_keys:
                s2a_l44[f"s2a_l44_{k}"][ai, vi, si] = out[k]
            if vi == 0:
                for d in out["schism_drops"]:
                    avalanche_alpha_idx.append(ai)
                    avalanche_drops.append(d)
            done += 1
            if done % 24 == 0 or done == len(tasks_l44):
                print(f"  Stage 2A-L44 progress: {done}/{len(tasks_l44)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Stage 2B: Trojan impostor invasion test
    alphas_2b = [0.00, 0.05, 0.15, 0.40, 0.80]
    fresh_flags = [True, False]
    seeds_2b = 16
    print(f"[4/4] Stage 2B Trojan impostor invasion test ({len(alphas_2b)*2*seeds_2b} runs)", flush=True)
    s2b_keys = [
        "valid_invasion", "host_share_pre", "host_share_post50", "host_share_end",
        "impostor_attack_delta", "impostor_survived_50", "post_schisms",
    ]
    shape_2b = (len(alphas_2b), len(fresh_flags), seeds_2b)
    s2b_arrs = {f"s2b_{k}": np.full(shape_2b, np.nan, dtype=np.float64) for k in s2b_keys}
    tasks_2b = [
        (ai, fi, si, a_val, f_flag)
        for ai, a_val in enumerate(alphas_2b)
        for fi, f_flag in enumerate(fresh_flags)
        for si in range(seeds_2b)
    ]
    with ctx.Pool(processes=workers) as pool:
        for ai, fi, si, out in pool.imap_unordered(_worker_stage2b, tasks_2b):
            for k in s2b_keys:
                s2b_arrs[f"s2b_{k}"][ai, fi, si] = out[k]

    all_arrays: Dict[str, np.ndarray] = {}
    all_arrays.update(s2a_sl)
    all_arrays.update(s2a_fb)
    all_arrays.update(s2a_l44)
    all_arrays.update(s2b_arrs)
    all_arrays["schism_avalanche_drops"] = np.array(avalanche_drops, dtype=np.int32)
    all_arrays["schism_avalanche_alpha_idx"] = np.array(avalanche_alpha_idx, dtype=np.int32)

    axes = {
        "alpha": {"values": np.array(alphas, dtype=np.float64), "label": "parameter_influence"},
        "color_adopt_prob": {"values": np.array(adopt_probs, dtype=np.float64), "label": "color_adopt_prob"},
        "color_visible": {"values": np.array([1, 0], dtype=np.int32), "label": "color_visible"},
        "seed_2a": {"values": np.arange(seeds_2a, dtype=np.int32), "label": "seed"},
        "seed_l44": {"values": np.arange(seeds_l44, dtype=np.int32), "label": "seed"},
        "alpha_2b": {"values": np.array(alphas_2b, dtype=np.float64), "label": "parameter_influence"},
        "fresh_schism": {"values": np.array([1, 0], dtype=np.int32), "label": "fresh_schism_color"},
        "seed_2b": {"values": np.arange(seeds_2b, dtype=np.int32), "label": "seed"},
    }
    ds_meta: Dict[str, Dict[str, Any]] = {}
    for k in s2a_keys:
        ds_meta[f"s2a_sl_{k}"] = {"dims": ["alpha", "color_adopt_prob", "color_visible", "seed_2a"]}
        ds_meta[f"s2a_fb_{k}"] = {"dims": ["alpha", "color_visible", "seed_2a"]}
        ds_meta[f"s2a_l44_{k}"] = {"dims": ["alpha", "color_visible", "seed_l44"]}
    for k in s2b_keys:
        ds_meta[f"s2b_{k}"] = {"dims": ["alpha_2b", "fresh_schism", "seed_2b"]}

    write_h5_with_scales(
        out_h5,
        all_arrays,
        axes,
        ds_meta,
        attrs={
            "study": "Q-02 Mind-Nudging Gifts, Gene-Norm Collapse, and Schism Avalanches",
            "premise": "A-02",
            "rounds_2a": rounds_2a,
            "runtime_seconds": round(time.perf_counter() - t_start, 2),
        },
    )

    def _nm(arr: np.ndarray) -> float:
        v = arr[np.isfinite(arr)]
        return float(np.mean(v)) if v.size else float("nan")

    pi_vis = _nm(s2a_sl["s2a_sl_parochialism_Pi"][:, :, 0, :])
    pi_blind = _nm(s2a_sl["s2a_sl_parochialism_Pi"][:, :, 1, :])
    metrics = {
        "surv_sl_l32": float(np.mean(s2a_sl["s2a_sl_survived"])),
        "surv_sl_l44": float(np.mean(s2a_l44["s2a_l44_survived"])),
        "surv_fb_alpha0": float(np.mean(s2a_fb["s2a_fb_survived"][0])),
        "surv_fb_alpha03": float(np.mean(s2a_fb["s2a_fb_survived"][5])),
        "surv_fb_alpha10": float(np.mean(s2a_fb["s2a_fb_survived"][7])),
        "fb_early_l2_alpha0": _nm(s2a_fb["s2a_fb_early_gene_l2"][0]),
        "fb_early_l2_alpha03": _nm(s2a_fb["s2a_fb_early_gene_l2"][5]),
        "fb_early_l2_alpha10": _nm(s2a_fb["s2a_fb_early_gene_l2"][7]),
        "pi_vis_sl": pi_vis,
        "pi_blind_sl": pi_blind,
        "delta_pi_vis_minus_blind": float(pi_vis - pi_blind),
        "falsebeard_sl_alpha0": _nm(s2a_sl["s2a_sl_falsebeard_load"][0, :, 0, :]),
        "falsebeard_sl_alpha10": _nm(s2a_sl["s2a_sl_falsebeard_load"][7, :, 0, :]),
        "impostor_atk_delta_alpha0": _nm(s2b_arrs["s2b_impostor_attack_delta"][0, 0, :]),
        "impostor_atk_delta_alpha08": _nm(s2b_arrs["s2b_impostor_attack_delta"][4, 0, :]),
        "n_schism_avalanche_events": float(len(avalanche_drops)),
        "runtime_seconds": float(round(time.perf_counter() - t_start, 2)),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Q-02 Chromodynamics & Falsebeard Sweep (v2)")
    parser.add_argument("--host", default="Haku")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--out", default="runs/wave1_q01_q04/q02_chromodynamics.h5")
    args = parser.parse_args()

    if args.local:
        run_local(args.workers, REPO_ROOT / args.out)
        return 0

    return run_remote_and_pull(
        host=args.host,
        script_rel="scripts/explore/run_q02_chromodynamics.py",
        remote_args=["--workers", str(args.workers), "--out", args.out],
        output_rel_paths=[args.out],
    )


if __name__ == "__main__":
    raise SystemExit(main())
