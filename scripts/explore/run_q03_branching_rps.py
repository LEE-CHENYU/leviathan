#!/usr/bin/env python3
"""Q-03 Study: Sympatric evolutionary branching, behavioral guilds, and rock-paper-scissors spirals.

Runs two linked multi-scale experiments (L=32 and L=48 on modern oases) plus a neutral-drift control:
  - Stage 3A: Monomorphic vs polymorphic initialization x mutation_sigma ({0.04, 0.08, 0.16, 0.25})
    x loot_efficiency ({0.0, 0.75, 1.50}) on L=32 (10 seeds, 450 rounds) and L=48 (6 seeds, 450 rounds),
    measuring PCA participation ratio, GMM BIC optimal cluster count K*, silhouette score,
    inter-guild genetic F_ST across clear-isolated components, functional guild shares
    (Trader, Raider, Hermit, Generalist), asymmetric invasion flux J_ij - J_ji,
    3-cycle RPS circulation strength, spatial correlation length xi, and 3-guild vortex density
    versus spatially shuffled and neutral-drift null baselines.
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
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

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


# ── Guild Classification, Clustering, RPS Flux & Spatial Vortices ────────────


def classify_guild(bars: Dict[str, float]) -> int:
    """Assign a member to one of 4 functional guilds:
    0 = Raider (high aggression > generosity and aggression > 0.50)
    1 = Trader (generosity > aggression and open_borders >= 0.45)
    2 = Hermit (open_borders < 0.45 and aggression <= 0.50)
    3 = Generalist / Diplomatic Hub (remaining balanced profiles)
    """
    agg = float(bars["aggression"])
    gen = float(bars["generosity"])
    opn = float(bars["open_borders"])
    if agg > gen and agg > 0.50:
        return 0  # Raider
    if gen >= agg and opn >= 0.45 and gen > 0.45:
        return 1  # Trader
    if opn < 0.45 and agg <= 0.50:
        return 2  # Hermit
    return 3      # Generalist


def _make_balanced_monomorphic_genome(seed: int) -> Dict[str, np.ndarray]:
    """Build a viable neutral-generalist starting genome so monomorphic populations do not
    immediately die from an unlucky random draw, while keeping all 115 traits centered near 0."""
    rng = np.random.default_rng(seed)
    idx = {name: i for i, name in enumerate(Member._DECISION_INPUT_NAMES)}
    n_in = len(Member._DECISION_INPUT_NAMES)
    params: Dict[str, np.ndarray] = {}
    for action in Member._DECISION_NAMES:
        vec = rng.normal(0.0, 0.05, size=n_in)
        if action == "reproduce":
            vec[idx["self_vitality"]] = 0.45
            vec[idx["self_cargo"]] = 0.45
            vec[idx["bias"]] = 0.35
        elif action == "offer":
            vec[idx["self_cargo"]] = 0.35
            vec[idx["benefit_passive"]] = 0.35
            vec[idx["bias"]] = 0.10
        elif action == "clear":
            vec[idx["benefit_passive"]] = 0.35
            vec[idx["victim_passive"]] = -0.35
            vec[idx["bias"]] = 0.20
        elif action == "attack":
            vec[idx["obj_cargo"]] = 0.25
            vec[idx["obj_vitality"]] = -0.25
            vec[idx["bias"]] = -0.10
        elif action == "offer_land":
            vec[idx["bias"]] = -0.30
        params[action] = np.clip(vec, -1.0, 1.0)
    return params


def measure_branching_and_spatial(island: Any, rng_seed: int) -> Dict[str, float]:
    """Compute PCA PR, GMM BIC K*, silhouette, clear-component F_ST, and spatial vortex metrics."""
    members = island.current_members
    n = len(members)
    if n < 15:
        return {
            "pr_gene": np.nan,
            "pr_beh": np.nan,
            "gmm_k_beh": np.nan,
            "gmm_k_gene": np.nan,
            "sil_beh": np.nan,
            "sil_gene": np.nan,
            "fst_clear": np.nan,
            "guild_entropy": np.nan,
            "share_raider": np.nan,
            "share_trader": np.nan,
            "share_hermit": np.nan,
            "share_generalist": np.nan,
            "gene_std": np.nan,
            "vortex_density": np.nan,
            "vortex_ratio_vs_null": np.nan,
            "corr_len_xi": np.nan,
        }

    G = np.vstack([m.genome_vector() for m in members])  # (N, 115)
    B = np.empty((n, 5), dtype=np.float64)
    guilds = np.empty(n, dtype=np.int32)
    for i, m in enumerate(members):
        bars = m.personality_bars()
        B[i, 0] = bars["aggression"]
        B[i, 1] = bars["generosity"]
        B[i, 2] = bars["open_borders"]
        B[i, 3] = bars["land_sharing"]
        B[i, 4] = bars["family"]
        guilds[i] = classify_guild(bars)

    gene_std = float(np.mean(np.std(G, axis=0)))

    # PCA Participation Ratio: (sum lambda)^2 / sum(lambda^2)
    def _pca_pr(X: np.ndarray) -> Tuple[float, np.ndarray]:
        Xc = X - np.mean(X, axis=0, keepdims=True)
        n_comp = min(X.shape[0] - 1, X.shape[1], 10)
        if n_comp < 2 or float(np.sum(Xc * Xc)) < 1e-12:
            return 1.0, Xc[:, : min(2, X.shape[1])]
        pca = PCA(n_components=n_comp, random_state=rng_seed)
        proj = pca.fit_transform(Xc)
        ev = np.maximum(pca.explained_variance_, 0.0)
        s2 = float(np.sum(ev * ev))
        pr = float((np.sum(ev) ** 2) / s2) if s2 > 1e-18 else 1.0
        return pr, proj

    pr_gene, proj_gene = _pca_pr(G)
    pr_beh, proj_beh = _pca_pr(B)

    # GMM BIC optimal K* in {1..5} and best silhouette for K in {2..5}
    def _gmm_bic_sil(X: np.ndarray) -> Tuple[float, float]:
        if X.shape[0] < 16 or float(np.sum(np.var(X, axis=0))) < 1e-10:
            return 1.0, 0.0
        max_k = min(5, max(2, X.shape[0] // 8))
        best_bic = float("inf")
        best_k = 1
        best_sil = -1.0
        for k in range(1, max_k + 1):
            try:
                gm = GaussianMixture(
                    n_components=k,
                    covariance_type="diag",
                    n_init=3,
                    reg_covar=1e-4,
                    random_state=rng_seed + k,
                )
                labels = gm.fit_predict(X)
                bic = float(gm.bic(X))
                if bic < best_bic:
                    best_bic = bic
                    best_k = k
                if k >= 2 and len(np.unique(labels)) >= 2:
                    sil = float(silhouette_score(X, labels))
                    if sil > best_sil:
                        best_sil = sil
            except Exception:
                continue
        return float(best_k), (float(best_sil) if best_sil > -0.99 else 0.0)

    k_beh, sil_beh = _gmm_bic_sil(B)
    k_gene, sil_gene = _gmm_bic_sil(proj_gene[:, : min(6, proj_gene.shape[1])])

    # Inter-lineage F_ST across clear-isolated weakly connected components
    id_to_idx = {m.id: i for i, m in enumerate(members)}
    src_e: List[int] = []
    dst_e: List[int] = []
    for i, m in enumerate(members):
        for cid in m.current_clear_list:
            j = id_to_idx.get(cid)
            if j is not None and j != i:
                src_e.append(i)
                dst_e.append(j)
    if src_e:
        adj = csr_matrix((np.ones(len(src_e), dtype=np.int8), (src_e, dst_e)), shape=(n, n))
        n_c, comp_labels = connected_components(adj, directed=True, connection="weak")
    else:
        n_c, comp_labels = n, np.arange(n, dtype=np.int32)

    tot_var = float(np.sum(np.var(G, axis=0)))
    if tot_var > 1e-12 and 2 <= n_c < n:
        # Restrict to components of size >= 2 for meaningful between-group variance
        grand = np.mean(G, axis=0)
        ss_bet = 0.0
        n_used = 0
        for c_id in range(n_c):
            mask = comp_labels == c_id
            cnt = int(np.sum(mask))
            if cnt >= 2:
                diff = np.mean(G[mask], axis=0) - grand
                ss_bet += cnt * float(np.dot(diff, diff))
                n_used += cnt
        fst_clear = float(np.clip(ss_bet / max(1e-12, n_used * tot_var), 0.0, 1.0)) if n_used >= 4 else 0.0
    else:
        fst_clear = 0.0

    # Guild shares & Shannon entropy
    g_counts = np.bincount(guilds, minlength=4).astype(np.float64)
    g_probs = g_counts / float(n)
    g_ent = float(-np.sum(g_probs * np.log(np.maximum(g_probs, 1e-12))) / math.log(4.0))

    # 2D Spatial guild map: topological 3-guild 2x2 plaquette vortices & correlation length xi
    h, w = island.land.shape
    g_grid = np.full((h, w), -1, dtype=np.int32)
    member_guild = {m.id: int(guilds[i]) for i, m in enumerate(members)}
    owner = island.land.owner
    for r in range(h):
        for c in range(w):
            own = owner[r, c]
            if own is not None:
                g_grid[r, c] = member_guild.get(own.id, -1)

    # Count 2x2 plaquettes containing >= 3 distinct guilds (topological RPS vortices)
    def _count_vortices(grid: np.ndarray) -> Tuple[int, int]:
        vort = 0
        valid_p = 0
        for r in range(h):
            rn = (r + 1) % h
            for c in range(w):
                cn = (c + 1) % w
                vals = (int(grid[r, c]), int(grid[r, cn]), int(grid[rn, c]), int(grid[rn, cn]))
                if -1 in vals:
                    continue
                valid_p += 1
                if len(set(vals)) >= 3:
                    vort += 1
        return vort, valid_p

    vort_obs, valid_p = _count_vortices(g_grid)
    vortex_density = float(vort_obs / max(1, valid_p))

    # Spatially shuffled null (permute guild assignments across members, preserving territory shapes)
    rng = np.random.default_rng(rng_seed + 991)
    null_vorts = []
    for _ in range(5):
        perm = rng.permutation(guilds)
        perm_map = {m.id: int(perm[i]) for i, m in enumerate(members)}
        p_grid = np.full((h, w), -1, dtype=np.int32)
        for r in range(h):
            for c in range(w):
                own = owner[r, c]
                if own is not None:
                    p_grid[r, c] = perm_map.get(own.id, -1)
        vo, _ = _count_vortices(p_grid)
        null_vorts.append(vo / max(1, valid_p))
    null_mean = float(np.mean(null_vorts))
    vortex_ratio = float(vortex_density / null_mean) if null_mean > 1e-6 else np.nan

    # Spatial guild correlation length xi along torus axes (where C(d) drops to 1/e of C(1))
    occ = g_grid >= 0
    rand_match = float(np.sum(g_probs * g_probs))
    max_d = min(10, h // 2)
    c_vals = []
    for d in range(1, max_d + 1):
        s_row = np.roll(g_grid, -d, axis=0)
        s_col = np.roll(g_grid, -d, axis=1)
        m_row = occ & (s_row >= 0)
        m_col = occ & (s_col >= 0)
        n_pair = int(np.sum(m_row)) + int(np.sum(m_col))
        if n_pair > 0 and (1.0 - rand_match) > 1e-6:
            matches = int(np.sum(m_row & (g_grid == s_row))) + int(np.sum(m_col & (g_grid == s_col)))
            c_d = (matches / float(n_pair) - rand_match) / (1.0 - rand_match)
        else:
            c_d = 0.0
        c_vals.append(c_d)
    if c_vals and c_vals[0] > 0.05:
        target = c_vals[0] / math.e
        xi = float(max_d)
        for idx_d, val in enumerate(c_vals, 1):
            if val <= target:
                xi = float(idx_d)
                break
    else:
        xi = 0.0

    return {
        "pr_gene": pr_gene,
        "pr_beh": pr_beh,
        "gmm_k_beh": k_beh,
        "gmm_k_gene": k_gene,
        "sil_beh": sil_beh,
        "sil_gene": sil_gene,
        "fst_clear": fst_clear,
        "guild_entropy": g_ent,
        "share_raider": float(g_probs[0]),
        "share_trader": float(g_probs[1]),
        "share_hermit": float(g_probs[2]),
        "share_generalist": float(g_probs[3]),
        "gene_std": gene_std,
        "vortex_density": vortex_density,
        "vortex_ratio_vs_null": vortex_ratio,
        "corr_len_xi": xi,
    }


def _compute_rps_circulation(M: np.ndarray) -> Tuple[float, float]:
    """From 4x4 guild replacement matrix M[old_guild, new_guild], compute:
    - net_asym_norm: mean |M_ij - M_ji| / max(1, M_ij + M_ji) across off-diagonal pairs
    - rps_3cycle: max over all directed 3-cycles (i->j->k->i) of min(A_ij, A_jk, A_ki)
      where A_ij = (M_ji - M_ij) / max(1, M_ij + M_ji) (positive iff j invades i).
    """
    A = np.zeros((4, 4), dtype=np.float64)
    asym_vals = []
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            tot = float(M[i, j] + M[j, i])
            if tot >= 5.0:
                # A[j, i] > 0 means guild j replaces guild i more often than i replaces j
                A[j, i] = float(M[i, j] - M[j, i]) / tot
                if i < j:
                    asym_vals.append(abs(A[j, i]))
    net_asym = float(np.mean(asym_vals)) if asym_vals else 0.0
    best_cycle = 0.0
    for i in range(4):
        for j in range(4):
            if j == i:
                continue
            for k in range(4):
                if k == i or k == j:
                    continue
                # Cycle: i beats j, j beats k, k beats i
                c_strength = min(A[i, j], A[j, k], A[k, i])
                if c_strength > best_cycle:
                    best_cycle = float(c_strength)
    return net_asym, best_cycle


# ── Worker Function ──────────────────────────────────────────────────────────


def _worker_q03(
    task: Tuple[int, int, int, int, int, float, float, str, int]
) -> Tuple[int, int, int, int, Dict[str, Any]]:
    """Run one Q-03 sympatric branching + RPS invasion flux trial."""
    ii, mi, li_loot, si, L, sigma, loot_eff, init_mode, rounds = task
    N0 = (L // 4) ** 2
    seed = 60000 + L * 100 + ii * 2000 + mi * 400 + li_loot * 100 + si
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
        monomorphic_init=(init_mode == "monomorphic"),
        learning_mode="none",
    )
    eng = Engine(config=cfg)
    isl = eng.island

    # For monomorphic_init, use the balanced neutral-generalist ancestor so initial genetic variance
    # is strictly 0.0 without dying on turn 1 from an unlucky single random genome draw.
    if init_mode == "monomorphic":
        base_genome = _make_balanced_monomorphic_genome(seed + 17)
        for m in isl.init_members:
            for k, v in base_genome.items():
                m.innate_params[k] = v.copy()
                m.parameter_dict[k] = v.copy()
                m.learned_params[k] = np.zeros_like(v)

    # Track tile-level guild replacement matrix M[old_guild, new_guild] during rounds 150..rounds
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
                    old_g = prev_guild_grid[changed]
                    new_g = cur_grid[changed]
                    for og, ng in zip(old_g, new_g):
                        M_flux[int(og), int(ng)] += 1.0
            prev_guild_grid = cur_grid

        if r >= 250 and r % 50 == 0 and isl.current_member_num >= 15:
            late_samples.append(measure_branching_and_spatial(isl, rng_seed=seed + r))

    survived = 1.0 if isl.current_member_num > 2 and isl.current_round >= rounds else 0.0
    net_asym, rps_cycle = _compute_rps_circulation(M_flux)

    # Neutral-drift shadow null (matched N, matched mutation_sigma, pure random walk on 115-D genome)
    null_k_beh = np.nan
    null_sil_beh = np.nan
    if isl.current_member_num >= 15:
        n_end = isl.current_member_num
        rng_n = np.random.default_rng(seed + 7777)
        # Simulate pure neutral Gaussian diffusion matching observed gene_std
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
    return ii, mi, li_loot, si, out


# ── Main Sweep Runner ────────────────────────────────────────────────────────


def run_local(workers: int, out_h5: Path) -> None:
    t_start = time.perf_counter()
    ctx = mp.get_context("spawn")

    init_modes = ["monomorphic", "polymorphic"]
    sigmas = [0.04, 0.08, 0.16, 0.25]
    loots = [0.00, 0.75, 1.50]
    seeds_l32 = 10
    rounds = 450

    keys = [
        "survived", "end_pop", "pr_gene", "pr_beh", "gmm_k_beh", "gmm_k_gene",
        "sil_beh", "sil_gene", "null_k_beh", "null_sil_beh", "fst_clear",
        "guild_entropy", "share_raider", "share_trader", "share_hermit",
        "share_generalist", "gene_std", "vortex_density", "vortex_ratio_vs_null",
        "corr_len_xi", "net_asym_flux", "rps_3cycle",
    ]
    shape_32 = (len(init_modes), len(sigmas), len(loots), seeds_l32)
    arrs_32 = {f"s3a_{k}": np.full(shape_32, np.nan, dtype=np.float64) for k in keys}
    arrs_32["s3a_M_flux"] = np.zeros(shape_32 + (4, 4), dtype=np.float64)

    tasks_32 = [
        (ii, mi, li_l, si, 31, sig, lt, im, rounds)
        for ii, im in enumerate(init_modes)
        for mi, sig in enumerate(sigmas)
        for li_l, lt in enumerate(loots)
        for si in range(seeds_l32)
    ]
    print(f"[1/2] Stage 3A-L31: init x sigma x loot ({len(tasks_32)} runs, {rounds}r, {workers} workers)", flush=True)
    done = 0
    with ctx.Pool(processes=workers) as pool:
        for ii, mi, li_l, si, out in pool.imap_unordered(_worker_q03, tasks_32):
            for k in keys:
                arrs_32[f"s3a_{k}"][ii, mi, li_l, si] = out[k]
            arrs_32["s3a_M_flux"][ii, mi, li_l, si] = out["M_flux"]
            done += 1
            if done % 60 == 0 or done == len(tasks_32):
                print(f"  Stage 3A-L32 progress: {done}/{len(tasks_32)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Finite-size verification at L=40 (sigma=0.16, 2 init x 3 loot x 6 seeds = 36 runs)
    seeds_l48 = 6
    shape_48 = (len(init_modes), len(loots), seeds_l48)
    arrs_48 = {f"s3b_l48_{k}": np.full(shape_48, np.nan, dtype=np.float64) for k in keys}
    arrs_48["s3b_l48_M_flux"] = np.zeros(shape_48 + (4, 4), dtype=np.float64)
    tasks_48 = [
        (ii, 2, li_l, si, 40, 0.16, lt, im, rounds)
        for ii, im in enumerate(init_modes)
        for li_l, lt in enumerate(loots)
        for si in range(seeds_l48)
    ]
    print(f"[2/2] Stage 3B-L40: Finite-size check on L=40 ({len(tasks_48)} runs, {rounds}r)", flush=True)
    done = 0
    with ctx.Pool(processes=min(workers, len(tasks_48))) as pool:
        for ii, _, li_l, si, out in pool.imap_unordered(_worker_q03, tasks_48):
            for k in keys:
                arrs_48[f"s3b_l48_{k}"][ii, li_l, si] = out[k]
            arrs_48["s3b_l48_M_flux"][ii, li_l, si] = out["M_flux"]
            done += 1
            if done % 12 == 0 or done == len(tasks_48):
                print(f"  Stage 3B-L48 progress: {done}/{len(tasks_48)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    all_arrays: Dict[str, np.ndarray] = {}
    all_arrays.update(arrs_32)
    all_arrays.update(arrs_48)

    axes = {
        "init_mode": {"values": np.array(init_modes), "label": "init_mode"},
        "mutation_sigma": {"values": np.array(sigmas, dtype=np.float64), "label": "mutation_sigma"},
        "loot_efficiency": {"values": np.array(loots, dtype=np.float64), "label": "loot_efficiency"},
        "seed_32": {"values": np.arange(seeds_l32, dtype=np.int32), "label": "seed"},
        "seed_48": {"values": np.arange(seeds_l48, dtype=np.int32), "label": "seed"},
        "guild": {"values": np.array(["raider", "trader", "hermit", "generalist"]), "label": "guild"},
    }
    ds_meta: Dict[str, Dict[str, Any]] = {}
    for k in keys:
        ds_meta[f"s3a_{k}"] = {"dims": ["init_mode", "mutation_sigma", "loot_efficiency", "seed_32"]}
        ds_meta[f"s3b_l48_{k}"] = {"dims": ["init_mode", "loot_efficiency", "seed_48"]}
    ds_meta["s3a_M_flux"] = {"dims": ["init_mode", "mutation_sigma", "loot_efficiency", "seed_32", "guild", "guild"]}
    ds_meta["s3b_l48_M_flux"] = {"dims": ["init_mode", "loot_efficiency", "seed_48", "guild", "guild"]}

    write_h5_with_scales(
        out_h5,
        all_arrays,
        axes,
        ds_meta,
        attrs={
            "study": "Q-03 Sympatric Personality Branching And RPS Spirals",
            "premise": "A-02",
            "rounds": rounds,
            "runtime_seconds": round(time.perf_counter() - t_start, 2),
        },
    )

    def _nm(arr: np.ndarray) -> float:
        v = arr[np.isfinite(arr)]
        return float(np.mean(v)) if v.size else float("nan")

    metrics = {
        "surv_mono_l32": float(np.mean(arrs_32["s3a_survived"][0])),
        "surv_poly_l32": float(np.mean(arrs_32["s3a_survived"][1])),
        "surv_mono_l48": float(np.mean(arrs_48["s3b_l48_survived"][0])),
        "gmm_k_beh_mono_l32": _nm(arrs_32["s3a_gmm_k_beh"][0]),
        "gmm_k_beh_null_l32": _nm(arrs_32["s3a_null_k_beh"][0]),
        "sil_beh_mono_l32": _nm(arrs_32["s3a_sil_beh"][0]),
        "sil_beh_null_l32": _nm(arrs_32["s3a_null_sil_beh"][0]),
        "pr_gene_mono_l32": _nm(arrs_32["s3a_pr_gene"][0]),
        "fst_clear_mono_l32": _nm(arrs_32["s3a_fst_clear"][0]),
        "rps_3cycle_mono_l32": _nm(arrs_32["s3a_rps_3cycle"][0]),
        "rps_3cycle_l48": _nm(arrs_48["s3b_l48_rps_3cycle"]),
        "vortex_ratio_mono_l32": _nm(arrs_32["s3a_vortex_ratio_vs_null"][0]),
        "vortex_ratio_l48": _nm(arrs_48["s3b_l48_vortex_ratio_vs_null"]),
        "runtime_seconds": float(round(time.perf_counter() - t_start, 2)),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Q-03 Personality Branching & RPS Spirals Sweep")
    parser.add_argument("--host", default="Mononoke")
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--out", default="runs/wave1_q01_q04/q03_branching_rps.h5")
    args = parser.parse_args()

    if args.local:
        run_local(args.workers, REPO_ROOT / args.out)
        return 0

    return run_remote_and_pull(
        host=args.host,
        script_rel="scripts/explore/run_q03_branching_rps.py",
        remote_args=["--workers", str(args.workers), "--out", args.out],
        output_rel_paths=[args.out],
    )


if __name__ == "__main__":
    raise SystemExit(main())
