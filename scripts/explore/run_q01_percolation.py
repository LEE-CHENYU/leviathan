#!/usr/bin/env python3
"""Q-01 Study: Endogenous open-border percolation, self-organization, and absorbing-state scaling.

Runs three linked multi-scale experiments (L=28 and L=44 on modern oases, plus L=44 flat DP check):
  - Stage 1A: Static Bernoulli(p) clear-gate percolation curve (p in [0, 1]) to locate p_c(L)
    via finite-cluster susceptibility chi and test whether ecological surplus peaks near p_c.
  - Stage 1B: Endogenous evolving clear-gate hysteresis across init_clear_bias in {-0.8, 0.0, +0.8}
    and decision_threshold in {0.5, 0.8, 1.0, 1.3} to test whether evolution self-organizes to p_c.
  - Stage 1C: Absorbing-state density decay rho(t) across attack_cost on flat L=44 maps to test
    Directed Percolation scaling rho(t) ~ t^(-delta).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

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


# ── Percolation & Graph Order Parameters ─────────────────────────────────────


def measure_clear_graph(island: Any, static_p: float | None = None) -> Dict[str, float]:
    """Compute percolation order parameters on the live territory-adjacency + clear-passage graph."""
    members = island.current_members
    n = len(members)
    if n < 3:
        return {
            "p_open_border": 0.0,
            "p_open_mutual": 0.0,
            "S_giant_wcc": 0.0,
            "S_giant_scc": 0.0,
            "chi_wcc": 0.0,
            "chi_scc": 0.0,
            "reach_frac": 0.0,
            "k_eff": 0.0,
            "shortcut_ratio": np.nan,
            "r_clear_offer": np.nan,
            "r_clear_attack": np.nan,
            "clear_bias_mean": np.nan,
            "mean_border_deg": 0.0,
        }

    id_to_idx = {m.id: i for i, m in enumerate(members)}
    comp_graph = island.land.build_component_graph()
    comp_owner = comp_graph["comp_owner"]
    comp_adj = comp_graph["comp_adj_comps"]

    # Build direct territorial adjacency pairs (undirected)
    border_adj: List[set[int]] = [set() for _ in range(n)]
    for cid, nbs in enumerate(comp_adj):
        u = id_to_idx.get(comp_owner[cid].id)
        if u is None:
            continue
        bu = border_adj[u]
        for ncid in nbs:
            v = id_to_idx.get(comp_owner[ncid].id)
            if v is not None and v != u:
                bu.add(v)

    mean_border_deg = float(np.mean([len(s) for s in border_adj]))

    # Evaluate exact clear decisions on every directed adjacent border (host=u, traveler=v)
    if static_p is not None:
        rng = np.random.default_rng(int(island.current_round) * 10007 + n * 31 + 7)
        open_mat = rng.uniform(0.0, 1.0, size=(n, n)) < float(static_p)
    else:
        fast_ctx = island._build_clear_fast_ctx()
        if fast_ctx is not None:
            # Exact score_mat[u, v]: host u clearing traveler v
            nb_feat = fast_ctx["nb_feat"]
            score_mat = (
                fast_ctx["static_scores"]
                + fast_ctx["w4"][:, None] * nb_feat[:, None]
                + fast_ctx["w9"][:, None] * nb_feat[None, :]
            )
            open_mat = score_mat > float(fast_ctx["threshold"])
        else:
            open_mat = np.zeros((n, n), dtype=bool)
            for u in range(n):
                mu = members[u]
                for v in border_adj[u]:
                    open_mat[u, v] = bool(mu.decision("clear", members[v], island))

    # Extract directed open edges (v -> u means traveler v can pass through host u)
    # and compute direct border openness
    dir_edges_src: List[int] = []
    dir_edges_dst: List[int] = []
    n_dir_borders = 0
    n_dir_open = 0
    n_undir_borders = 0
    n_undir_mutual = 0

    for u in range(n):
        for v in border_adj[u]:
            n_dir_borders += 1
            if bool(open_mat[u, v]):
                n_dir_open += 1
                dir_edges_src.append(v)  # traveler v can traverse into u
                dir_edges_dst.append(u)
            if u < v:
                n_undir_borders += 1
                if bool(open_mat[u, v]) and bool(open_mat[v, u]):
                    n_undir_mutual += 1

    p_open_border = float(n_dir_open / max(1, n_dir_borders))
    p_open_mutual = float(n_undir_mutual / max(1, n_undir_borders))

    if dir_edges_src:
        adj_csr = csr_matrix(
            (np.ones(len(dir_edges_src), dtype=np.int8), (dir_edges_src, dir_edges_dst)),
            shape=(n, n),
        )
    else:
        adj_csr = csr_matrix((n, n), dtype=np.int8)

    def _comp_stats(connection: str) -> Tuple[float, float]:
        n_comp, labels = connected_components(adj_csr, directed=True, connection=connection)
        sizes = np.bincount(labels, minlength=n_comp).astype(np.float64)
        if sizes.size == 0:
            return 0.0, 0.0
        s_max = float(np.max(sizes))
        s_giant = s_max / float(n)
        # Finite-cluster susceptibility: exclude one largest component
        idx_max = int(np.argmax(sizes))
        finite = np.delete(sizes, idx_max)
        denom = float(np.sum(finite))
        chi = float(np.sum(finite * finite) / denom) if denom > 0.0 else 0.0
        return s_giant, chi

    s_wcc, chi_wcc = _comp_stats("weak")
    s_scc, chi_scc = _comp_stats("strong")

    # Actual engine transitive clear_list reachability & effective degree
    k_vals = [len(m.current_clear_list) for m in members]
    k_eff = float(np.mean(k_vals))
    reach_frac = float(k_eff / max(1, n - 1))

    # Shortcut ratio: graph hops (in open passage graph) / toroidal L1 tile distance
    # Sample up to 24 source nodes for fast exact BFS
    h, w = island.land.shape
    centroids = np.zeros((n, 2), dtype=np.float64)
    for i, m in enumerate(members):
        if m.owned_land:
            c = m.center_of_land(island.land)
            centroids[i, 0] = float(c[0])
            centroids[i, 1] = float(c[1])

    out_adj: List[List[int]] = [[] for _ in range(n)]
    for s_i, d_i in zip(dir_edges_src, dir_edges_dst):
        out_adj[s_i].append(d_i)

    ratios: List[float] = []
    step = max(1, n // 24)
    for src in range(0, n, step):
        dist = [-1] * n
        dist[src] = 0
        q = deque([src])
        while q:
            cur = q.popleft()
            d_next = dist[cur] + 1
            for nxt in out_adj[cur]:
                if dist[nxt] == -1:
                    dist[nxt] = d_next
                    q.append(nxt)
        r0, c0 = centroids[src]
        for dst in range(n):
            if dst != src and dist[dst] >= 2:
                dr = abs(centroids[dst, 0] - r0)
                dc = abs(centroids[dst, 1] - c0)
                d_torus = min(dr, h - dr) + min(dc, w - dc)
                if d_torus >= 1.0:
                    ratios.append(float(dist[dst]) / float(d_torus))
    shortcut_ratio = float(np.mean(ratios)) if ratios else np.nan

    # Strategy-link assortativity r_clear on open directed edges
    offer_prop = np.empty(n, dtype=np.float64)
    attack_prop = np.empty(n, dtype=np.float64)
    clear_bias = np.empty(n, dtype=np.float64)
    for i, m in enumerate(members):
        bars = m.personality_bars()
        offer_prop[i] = float(bars["generosity"])
        attack_prop[i] = float(bars["aggression"])
        clear_bias[i] = float(m.innate_params["clear"][-1])

    def _edge_corr(prop: np.ndarray) -> float:
        if len(dir_edges_src) < 6:
            return np.nan
        x = prop[dir_edges_dst]  # host
        y = prop[dir_edges_src]  # traveler
        sx = float(np.std(x))
        sy = float(np.std(y))
        if sx < 1e-9 or sy < 1e-9:
            return np.nan
        return float(np.corrcoef(x, y)[0, 1])

    return {
        "p_open_border": p_open_border,
        "p_open_mutual": p_open_mutual,
        "S_giant_wcc": s_wcc,
        "S_giant_scc": s_scc,
        "chi_wcc": chi_wcc,
        "chi_scc": chi_scc,
        "reach_frac": reach_frac,
        "k_eff": k_eff,
        "shortcut_ratio": shortcut_ratio,
        "r_clear_offer": _edge_corr(offer_prop),
        "r_clear_attack": _edge_corr(attack_prop),
        "clear_bias_mean": float(np.mean(clear_bias)),
        "mean_border_deg": mean_border_deg,
    }


# ── Worker Functions ─────────────────────────────────────────────────────────


def _worker_stage1a(task: Tuple[int, int, int, float, int, int]) -> Tuple[int, int, int, Dict[str, float]]:
    """Run one static_clear_prob percolation trial."""
    li, pi, si, p_val, L, rounds = task
    N0 = (L // 4) ** 2
    cfg = SimulationConfig.preset(
        "modern",
        land_shape=(L, L),
        init_member_num=N0,
        random_seed=10000 + li * 1000 + pi * 50 + si,
        static_clear_prob=float(p_val),
        free_genome_bounds=True,
        learning_mode="none",
    )
    eng = Engine(config=cfg)
    isl = eng.island

    sample_rounds = set(range(100, rounds + 1, 25))
    samples: List[Dict[str, float]] = []
    tot_trades = 0.0
    tot_raids = 0.0
    tot_births = 0.0
    tot_pop_steps = 0.0
    wealth_vals: List[float] = []

    for r in range(1, rounds + 1):
        if isl.current_member_num <= 2:
            break
        eng.step()
        n_cur = isl.current_member_num
        if r >= 100 and n_cur > 2:
            tot_pop_steps += n_cur
            tot_trades += len(isl.round_action_dict.get("benefit", {}))
            tot_raids += len(isl.round_action_dict.get("attack", {}))
            tot_births += len(isl.round_action_dict.get("reproduce", {}))
            wealth_vals.append(float(np.mean([m.cargo + m.vitality for m in isl.current_members])))
        if r in sample_rounds and n_cur > 2:
            samples.append(measure_clear_graph(isl, static_p=float(p_val)))

    survived = 1.0 if isl.current_member_num > 2 and isl.current_round >= rounds else 0.0

    def _agg(key: str) -> float:
        vals = [s[key] for s in samples if not math.isnan(s[key])]
        return float(np.mean(vals)) if vals else np.nan

    out = {
        "survived": survived,
        "end_round": float(isl.current_round),
        "end_pop": float(isl.current_member_num),
        "mean_wealth": float(np.mean(wealth_vals)) if wealth_vals else np.nan,
        "trade_per_cap": float(tot_trades / max(1.0, tot_pop_steps)) if tot_pop_steps > 0 else np.nan,
        "raid_per_cap": float(tot_raids / max(1.0, tot_pop_steps)) if tot_pop_steps > 0 else np.nan,
        "birth_per_cap": float(tot_births / max(1.0, tot_pop_steps)) if tot_pop_steps > 0 else np.nan,
        "p_open_border": _agg("p_open_border"),
        "p_open_mutual": _agg("p_open_mutual"),
        "S_giant_wcc": _agg("S_giant_wcc"),
        "S_giant_scc": _agg("S_giant_scc"),
        "chi_wcc": _agg("chi_wcc"),
        "chi_scc": _agg("chi_scc"),
        "reach_frac": _agg("reach_frac"),
        "k_eff": _agg("k_eff"),
        "shortcut_ratio": _agg("shortcut_ratio"),
        "mean_border_deg": _agg("mean_border_deg"),
    }
    return li, pi, si, out


def _worker_stage1b(
    task: Tuple[int, int, int, int, int, float, float, int]
) -> Tuple[int, int, int, int, Dict[str, Any]]:
    """Run one endogenous evolving clear-gate hysteresis trial."""
    li, bi, ti, si, L, init_bias, thresh, rounds = task
    N0 = (L // 4) ** 2
    cfg = SimulationConfig.preset(
        "modern",
        land_shape=(L, L),
        init_member_num=N0,
        random_seed=20000 + li * 2000 + bi * 500 + ti * 50 + si,
        static_clear_prob=None,
        init_clear_bias=float(init_bias),
        decision_threshold=float(thresh),
        free_genome_bounds=True,
        learning_mode="none",
    )
    eng = Engine(config=cfg)
    isl = eng.island

    # Record trajectory at 9 checkpoints: [10, 50, 100, 150, 200, 250, 300, 350, 400]
    checkpoints = [10, 50, 100, 150, 200, 250, 300, 350, rounds]
    cp_idx = {r: i for i, r in enumerate(checkpoints)}
    n_cp = len(checkpoints)
    traj_p_open = np.full(n_cp, np.nan, dtype=np.float64)
    traj_s_wcc = np.full(n_cp, np.nan, dtype=np.float64)
    traj_chi_wcc = np.full(n_cp, np.nan, dtype=np.float64)
    traj_bias = np.full(n_cp, np.nan, dtype=np.float64)
    traj_pop = np.zeros(n_cp, dtype=np.float64)

    late_samples: List[Dict[str, float]] = []
    tot_trades = 0.0
    tot_raids = 0.0
    tot_pop_steps = 0.0
    wealth_vals: List[float] = []

    for r in range(1, rounds + 1):
        if isl.current_member_num <= 2:
            break
        eng.step()
        n_cur = isl.current_member_num
        if r >= 250 and n_cur > 2:
            tot_pop_steps += n_cur
            tot_trades += len(isl.round_action_dict.get("benefit", {}))
            tot_raids += len(isl.round_action_dict.get("attack", {}))
            wealth_vals.append(float(np.mean([m.cargo + m.vitality for m in isl.current_members])))
        if r in cp_idx and n_cur > 2:
            idx = cp_idx[r]
            m = measure_clear_graph(isl, static_p=None)
            traj_p_open[idx] = m["p_open_border"]
            traj_s_wcc[idx] = m["S_giant_wcc"]
            traj_chi_wcc[idx] = m["chi_wcc"]
            traj_bias[idx] = m["clear_bias_mean"]
            traj_pop[idx] = float(n_cur)
            if r >= 250:
                late_samples.append(m)

    survived = 1.0 if isl.current_member_num > 2 and isl.current_round >= rounds else 0.0

    def _agg(key: str) -> float:
        vals = [s[key] for s in late_samples if not math.isnan(s[key])]
        return float(np.mean(vals)) if vals else np.nan

    out = {
        "survived": survived,
        "end_round": float(isl.current_round),
        "end_pop": float(isl.current_member_num),
        "mean_wealth": float(np.mean(wealth_vals)) if wealth_vals else np.nan,
        "trade_per_cap": float(tot_trades / max(1.0, tot_pop_steps)) if tot_pop_steps > 0 else np.nan,
        "raid_per_cap": float(tot_raids / max(1.0, tot_pop_steps)) if tot_pop_steps > 0 else np.nan,
        "p_open_border": _agg("p_open_border"),
        "p_open_mutual": _agg("p_open_mutual"),
        "S_giant_wcc": _agg("S_giant_wcc"),
        "S_giant_scc": _agg("S_giant_scc"),
        "chi_wcc": _agg("chi_wcc"),
        "chi_scc": _agg("chi_scc"),
        "reach_frac": _agg("reach_frac"),
        "k_eff": _agg("k_eff"),
        "shortcut_ratio": _agg("shortcut_ratio"),
        "r_clear_offer": _agg("r_clear_offer"),
        "r_clear_attack": _agg("r_clear_attack"),
        "clear_bias_mean": _agg("clear_bias_mean"),
        "traj_p_open": traj_p_open,
        "traj_s_wcc": traj_s_wcc,
        "traj_chi_wcc": traj_chi_wcc,
        "traj_bias": traj_bias,
        "traj_pop": traj_pop,
    }
    return li, bi, ti, si, out


def _worker_stage1c(task: Tuple[int, int, float, int, int]) -> Tuple[int, int, np.ndarray, float]:
    """Run one absorbing-state extinction density decay trial on flat L=44."""
    ai, si, attack_cost, L, rounds = task
    N0 = (L // 4) ** 2
    cfg = SimulationConfig(
        land_shape=(L, L),
        init_member_num=N0,
        random_seed=30000 + ai * 100 + si,
        terrain_preset="flat",
        free_genome_bounds=True,
        attack_cost=float(attack_cost),
        loot_efficiency=0.75,
        retaliation_rate=0.25,
        trade_synergy=1.15,
        learning_mode="none",
    )
    eng = Engine(config=cfg)
    isl = eng.island
    rho = np.zeros(rounds, dtype=np.float64)
    area = float(L * L)
    for r in range(rounds):
        if isl.current_member_num <= 2:
            break
        eng.step()
        rho[r] = float(isl.current_member_num) / area
    survived = 1.0 if isl.current_member_num > 2 and isl.current_round >= rounds else 0.0
    return ai, si, rho, survived


# ── Main Sweep Runner ────────────────────────────────────────────────────────


def run_local(workers: int, out_h5: Path) -> None:
    t_start = time.perf_counter()
    ctx = mp.get_context("spawn")

    # Stage 1A: Static percolation phase curve across THREE grid scales (all L^2 <= 1000 fast path)
    grid_sizes = [20, 26, 31]
    p_grid = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.65, 0.80, 1.00]
    seeds_1a = 12
    rounds_1a = 300

    print(f"[1/3] Stage 1A: Static clear percolation curve ({len(grid_sizes)}x{len(p_grid)}x{seeds_1a}={len(grid_sizes)*len(p_grid)*seeds_1a} runs, {workers} workers)", flush=True)
    tasks_1a = [
        (li, pi, si, p_val, L, rounds_1a)
        for li, L in enumerate(grid_sizes)
        for pi, p_val in enumerate(p_grid)
        for si in range(seeds_1a)
    ]
    s1a_keys = [
        "survived", "end_round", "end_pop", "mean_wealth", "trade_per_cap", "raid_per_cap",
        "birth_per_cap", "p_open_border", "p_open_mutual", "S_giant_wcc", "S_giant_scc",
        "chi_wcc", "chi_scc", "reach_frac", "k_eff", "shortcut_ratio", "mean_border_deg",
    ]
    s1a_arrs = {
        f"s1a_{k}": np.full((len(grid_sizes), len(p_grid), seeds_1a), np.nan, dtype=np.float64)
        for k in s1a_keys
    }
    done = 0
    with ctx.Pool(processes=workers) as pool:
        for li, pi, si, out in pool.imap_unordered(_worker_stage1a, tasks_1a):
            for k in s1a_keys:
                s1a_arrs[f"s1a_{k}"][li, pi, si] = out[k]
            done += 1
            if done % 60 == 0 or done == len(tasks_1a):
                print(f"  Stage 1A progress: {done}/{len(tasks_1a)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Stage 1B: Endogenous border self-organization & hysteresis across L in {24, 31} (fast exact path)
    grid_sizes_1b = [24, 31]
    init_biases = [-0.80, 0.00, 0.80]
    thresholds = [0.50, 0.80, 1.00, 1.30]
    seeds_1b = 14
    rounds_1b = 400
    checkpoints = [10, 50, 100, 150, 200, 250, 300, 350, rounds_1b]

    print(f"[2/3] Stage 1B: Endogenous clear evolution & hysteresis ({len(grid_sizes_1b)}x{len(init_biases)}x{len(thresholds)}x{seeds_1b}={len(grid_sizes_1b)*len(init_biases)*len(thresholds)*seeds_1b} runs)", flush=True)
    tasks_1b = [
        (li, bi, ti, si, L, b_val, th_val, rounds_1b)
        for li, L in enumerate(grid_sizes_1b)
        for bi, b_val in enumerate(init_biases)
        for ti, th_val in enumerate(thresholds)
        for si in range(seeds_1b)
    ]
    s1b_keys = [
        "survived", "end_round", "end_pop", "mean_wealth", "trade_per_cap", "raid_per_cap",
        "p_open_border", "p_open_mutual", "S_giant_wcc", "S_giant_scc",
        "chi_wcc", "chi_scc", "reach_frac", "k_eff", "shortcut_ratio",
        "r_clear_offer", "r_clear_attack", "clear_bias_mean",
    ]
    shape_1b = (len(grid_sizes_1b), len(init_biases), len(thresholds), seeds_1b)
    s1b_arrs = {f"s1b_{k}": np.full(shape_1b, np.nan, dtype=np.float64) for k in s1b_keys}
    for tk in ("traj_p_open", "traj_s_wcc", "traj_chi_wcc", "traj_bias", "traj_pop"):
        s1b_arrs[f"s1b_{tk}"] = np.full(shape_1b + (len(checkpoints),), np.nan, dtype=np.float64)

    done = 0
    with ctx.Pool(processes=workers) as pool:
        for li, bi, ti, si, out in pool.imap_unordered(_worker_stage1b, tasks_1b):
            for k in s1b_keys:
                s1b_arrs[f"s1b_{k}"][li, bi, ti, si] = out[k]
            for tk in ("traj_p_open", "traj_s_wcc", "traj_chi_wcc", "traj_bias", "traj_pop"):
                s1b_arrs[f"s1b_{tk}"][li, bi, ti, si, :] = out[tk]
            done += 1
            if done % 60 == 0 or done == len(tasks_1b):
                print(f"  Stage 1B progress: {done}/{len(tasks_1b)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Stage 1C: Absorbing-state extinction scaling on L=31 flat (fast exact path, 16 seeds)
    attack_costs = [0.0, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00]
    seeds_1c = 16
    rounds_1c = 400
    print(f"[3/3] Stage 1C: Absorbing-state density decay on L=31 flat ({len(attack_costs)*seeds_1c} runs)", flush=True)
    tasks_1c = [
        (ai, si, ac, 31, rounds_1c)
        for ai, ac in enumerate(attack_costs)
        for si in range(seeds_1c)
    ]
    s1c_rho = np.zeros((len(attack_costs), seeds_1c, rounds_1c), dtype=np.float64)
    s1c_surv = np.zeros((len(attack_costs), seeds_1c), dtype=np.float64)
    with ctx.Pool(processes=workers) as pool:
        for ai, si, rho, surv in pool.imap_unordered(_worker_stage1c, tasks_1c):
            s1c_rho[ai, si, :] = rho
            s1c_surv[ai, si] = surv

    # Package HDF5 with dimension scales
    all_arrays: Dict[str, np.ndarray] = {}
    all_arrays.update(s1a_arrs)
    all_arrays.update(s1b_arrs)
    all_arrays["s1c_rho"] = s1c_rho
    all_arrays["s1c_survived"] = s1c_surv

    axes = {
        "grid_size": {"values": np.array(grid_sizes, dtype=np.int32), "label": "grid_size"},
        "grid_size_1b": {"values": np.array(grid_sizes_1b, dtype=np.int32), "label": "grid_size"},
        "static_p": {"values": np.array(p_grid, dtype=np.float64), "label": "static_clear_prob"},
        "seed_1a": {"values": np.arange(seeds_1a, dtype=np.int32), "label": "seed"},
        "init_clear_bias": {"values": np.array(init_biases, dtype=np.float64), "label": "init_clear_bias"},
        "decision_threshold": {"values": np.array(thresholds, dtype=np.float64), "label": "decision_threshold"},
        "seed_1b": {"values": np.arange(seeds_1b, dtype=np.int32), "label": "seed"},
        "checkpoint_round": {"values": np.array(checkpoints, dtype=np.int32), "label": "round"},
        "attack_cost": {"values": np.array(attack_costs, dtype=np.float64), "label": "attack_cost"},
        "seed_1c": {"values": np.arange(seeds_1c, dtype=np.int32), "label": "seed"},
        "round_1c": {"values": np.arange(1, rounds_1c + 1, dtype=np.int32), "label": "round"},
    }
    ds_meta: Dict[str, Dict[str, Any]] = {}
    for k in s1a_keys:
        ds_meta[f"s1a_{k}"] = {"dims": ["grid_size", "static_p", "seed_1a"]}
    for k in s1b_keys:
        ds_meta[f"s1b_{k}"] = {"dims": ["grid_size_1b", "init_clear_bias", "decision_threshold", "seed_1b"]}
    for tk in ("traj_p_open", "traj_s_wcc", "traj_chi_wcc", "traj_bias", "traj_pop"):
        ds_meta[f"s1b_{tk}"] = {"dims": ["grid_size_1b", "init_clear_bias", "decision_threshold", "seed_1b", "checkpoint_round"]}
    ds_meta["s1c_rho"] = {"dims": ["attack_cost", "seed_1c", "round_1c"]}
    ds_meta["s1c_survived"] = {"dims": ["attack_cost", "seed_1c"]}

    write_h5_with_scales(
        out_h5,
        all_arrays,
        axes,
        ds_meta,
        attrs={
            "study": "Q-01 Open-Border Percolation Tipping Point",
            "premise": "A-02",
            "rounds_1a": rounds_1a,
            "rounds_1b": rounds_1b,
            "rounds_1c": rounds_1c,
            "runtime_seconds": round(time.perf_counter() - t_start, 2),
        },
    )

    # Compute summary metrics for METRICS_JSON
    def _nanmean(arr: np.ndarray) -> float:
        valid = arr[np.isfinite(arr)]
        return float(np.mean(valid)) if valid.size else float("nan")

    # Locate p_c via peak chi_wcc and chi_scc across L=20, 26, 31
    chi_wcc_l20 = np.nanmean(s1a_arrs["s1a_chi_wcc"][0], axis=1)
    chi_wcc_l26 = np.nanmean(s1a_arrs["s1a_chi_wcc"][1], axis=1)
    chi_wcc_l31 = np.nanmean(s1a_arrs["s1a_chi_wcc"][2], axis=1)
    chi_scc_l31 = np.nanmean(s1a_arrs["s1a_chi_scc"][2], axis=1)
    pc_wcc_l20 = float(p_grid[int(np.nanargmax(chi_wcc_l20))])
    pc_wcc_l26 = float(p_grid[int(np.nanargmax(chi_wcc_l26))])
    pc_wcc_l31 = float(p_grid[int(np.nanargmax(chi_wcc_l31))])
    pc_scc_l31 = float(p_grid[int(np.nanargmax(chi_scc_l31))])

    # Evolved p_open at default threshold=1.0 (ti=2) on L=31 (li=1) for closed (-0.8) vs neutral (0.0) vs open (+0.8)
    evo_closed_l31 = _nanmean(s1b_arrs["s1b_p_open_border"][1, 0, 2, :])
    evo_neutral_l31 = _nanmean(s1b_arrs["s1b_p_open_border"][1, 1, 2, :])
    evo_open_l31 = _nanmean(s1b_arrs["s1b_p_open_border"][1, 2, 2, :])
    evo_s_wcc_l31 = _nanmean(s1b_arrs["s1b_S_giant_wcc"][1, :, 2, :])
    evo_r_offer_l31 = _nanmean(s1b_arrs["s1b_r_clear_offer"][1, :, 2, :])
    surv_1a_l31 = float(np.mean(s1a_arrs["s1a_survived"][2]))
    surv_1b_l31 = float(np.mean(s1b_arrs["s1b_survived"][1]))

    metrics = {
        "pc_wcc_l20": pc_wcc_l20,
        "pc_wcc_l26": pc_wcc_l26,
        "pc_wcc_l31": pc_wcc_l31,
        "pc_scc_l31": pc_scc_l31,
        "chi_wcc_peak_l20": float(np.nanmax(chi_wcc_l20)),
        "chi_wcc_peak_l26": float(np.nanmax(chi_wcc_l26)),
        "chi_wcc_peak_l31": float(np.nanmax(chi_wcc_l31)),
        "evo_p_open_closed_l31_th1": evo_closed_l31,
        "evo_p_open_neutral_l31_th1": evo_neutral_l31,
        "evo_p_open_open_l31_th1": evo_open_l31,
        "evo_S_giant_wcc_l31_th1": evo_s_wcc_l31,
        "evo_r_clear_offer_l31_th1": evo_r_offer_l31,
        "surv_1a_l31": surv_1a_l31,
        "surv_1b_l31": surv_1b_l31,
        "runtime_seconds": float(round(time.perf_counter() - t_start, 2)),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Q-01 Open-Border Percolation Sweep")
    parser.add_argument("--host", default="Mononoke", help="Remote SSH host (ignored when --local)")
    parser.add_argument("--workers", type=int, default=44, help="Worker processes on compute host")
    parser.add_argument("--local", action="store_true", help="Execute locally (used on remote host)")
    parser.add_argument("--out", default="runs/wave1_q01_q04/q01_percolation.h5")
    args = parser.parse_args()

    if args.local:
        run_local(args.workers, REPO_ROOT / args.out)
        return 0

    return run_remote_and_pull(
        host=args.host,
        script_rel="scripts/explore/run_q01_percolation.py",
        remote_args=["--workers", str(args.workers), "--out", args.out],
        output_rel_paths=[args.out],
    )


if __name__ == "__main__":
    raise SystemExit(main())
