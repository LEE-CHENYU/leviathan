#!/usr/bin/env python3
"""Plot 10 atomic, 1-quantity-per-y-axis, plain-language figures for restructured Wave 1 claims (--plot-only).

Strictly enforces Lemmata v0.8.0 plotting discipline:
- One dedicated figure per atomic claim (no shared PNGs, no mosaics across unrelated variables).
- Strictly ONE quantity and ONE unit per y-axis (vertically stacked shared-x subplots for coupled quantities;
  ZERO twin y-axes / twinx(), ZERO mixed quantities on the same y-axis).
- Plain everyday English titles, axes, denominators, controls, and legends (no raw code keys).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import zeta as hurwitz_zeta

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "runs" / "wave1_q01_q04"
FIG_DIR = DATA_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.labelsize": 9.8,
        "legend.fontsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
        "grid.alpha": 0.28,
    }
)


def _save_and_emit(fig: plt.Figure, out_png: Path, tag: str, metrics: dict) -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[1/1] {tag} (--plot-only)", flush=True)
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)
    return metrics


# ── Study 1 (Q-01): PERC-01 & PERC-02 ────────────────────────────────────────


def plot_perc01() -> dict:
    """PERC-01: Static open-border percolation tipping point and survival corridor (3 stacked 1-qty panels)."""
    out_png = FIG_DIR / "fig_perc01_static_tipping_point.png"
    with h5py.File(DATA_DIR / "q01_percolation.h5", "r") as f:
        ps = f["axes/static_p"][:]
        surv_20 = np.mean(f["results/s1a_survived"][0], axis=1) * 100.0
        surv_26 = np.mean(f["results/s1a_survived"][1], axis=1) * 100.0
        surv_31 = np.mean(f["results/s1a_survived"][2], axis=1) * 100.0
        swcc_31 = np.nanmean(f["results/s1a_S_giant_wcc"][2], axis=1) * 100.0
        sscc_31 = np.nanmean(f["results/s1a_S_giant_scc"][2], axis=1) * 100.0
        chi_20 = np.nanmean(f["results/s1a_chi_wcc"][0], axis=1)
        chi_26 = np.nanmean(f["results/s1a_chi_wcc"][1], axis=1)
        chi_31 = np.nanmean(f["results/s1a_chi_wcc"][2], axis=1)

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.4, 7.6), dpi=180, gridspec_kw={"hspace": 0.14})
    for ax in axes:
        ax.axvspan(0.15, 0.35, color="#e0f2fe", alpha=0.55, zorder=0)
        ax.axvline(0.10, color="#0284c7", linestyle="--", linewidth=1.3, zorder=1)
        ax.axvline(0.20, color="#0369a1", linestyle=":", linewidth=1.2, zorder=1)
        ax.grid(True, linestyle=":", linewidth=0.6)

    # Panel 1: Island survival (%)
    axes[0].plot(ps, surv_31, color="#d97706", lw=2.3, marker="s", ms=4.8, label="31×31 oasis map (12 runs/point)")
    axes[0].plot(ps, surv_26, color="#f59e0b", lw=1.7, ls="--", marker="o", ms=4.0, label="26×26 oasis map (12 runs/point)")
    axes[0].plot(ps, surv_20, color="#94a3b8", lw=1.3, ls=":", marker="^", ms=3.5, label="20×20 oasis map (12 runs/point)")
    axes[0].set_ylabel("300-round survival\n(% of 12 runs)")
    axes[0].set_ylim(-5, 102)
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.2)
    axes[0].annotate(
        "Peak corridor\n(p = 0.15–0.35:\n72% mean on 31×31)",
        xy=(0.25, surv_31[5]),
        xytext=(0.42, 71),
        fontsize=8.1,
        color="#92400e",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb", ec="#fcd34d", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.0),
    )

    # Panel 2: Largest connected border cluster (% of residents)
    axes[1].plot(ps, swcc_31, color="#0f766e", lw=2.3, marker="o", ms=4.8, label="One-way connected giant cluster (31×31)")
    axes[1].plot(ps, sscc_31, color="#14b8a6", lw=1.8, ls="--", marker="D", ms=4.2, label="Two-way mutual giant cluster (31×31)")
    axes[1].set_ylabel("Largest cluster\n(% of residents)")
    axes[1].set_ylim(-5, 106)
    axes[1].legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.2)

    # Panel 3: Finite-cluster susceptibility chi
    axes[2].plot(ps, chi_31, color="#1e293b", lw=2.2, marker="^", ms=4.8, label="31×31 map (peak χ = 4.73 at p = 0.10)")
    axes[2].plot(ps, chi_26, color="#64748b", lw=1.6, ls="--", marker="s", ms=4.0, label="26×26 map (peak χ = 2.50 at p = 0.10)")
    axes[2].plot(ps, chi_20, color="#94a3b8", lw=1.4, ls=":", marker="o", ms=3.8, label="20×20 map (peak χ = 2.89 at p = 0.10)")
    axes[2].set_ylabel("Cluster susceptibility χ\n(mean non-giant size)")
    axes[2].set_ylim(0, 5.5)
    axes[2].set_xlim(-0.03, 1.03)
    axes[2].set_xlabel("Fixed open-border probability p (per directed pair; dashed = weak 0.10, dotted = two-way 0.20)")
    axes[2].legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.2)

    fig.suptitle("Fixed-Door Control: Open Borders Cross a Tipping Point at p = 0.10 Where Survival Peaks", y=0.995, fontsize=11.8)
    return _save_and_emit(
        fig,
        out_png,
        "plot_perc01",
        {
            "pc_wcc": 0.10,
            "pc_scc": 0.20,
            "peak_surv_31_pct": float(np.max(surv_31)),
            "chi_max_31": float(np.nanmax(chi_31)),
        },
    )


def plot_perc02() -> dict:
    """PERC-02: Endogenous border hysteresis across starting biases and decision thresholds (2 stacked 1-qty panels)."""
    out_png = FIG_DIR / "fig_perc02_border_hysteresis.png"
    with h5py.File(DATA_DIR / "q01_percolation.h5", "r") as f:
        thresh = f["axes/decision_threshold"][:]
        # L=31 is index 1 in grid_size_1b ([24, 31]), 14 seeds, 400 rounds
        p_open = np.nanmean(f["results/s1b_p_open_border"][1], axis=2)  # (3 biases, 4 thresholds)
        surv = np.mean(f["results/s1b_survived"][1], axis=2) * 100.0

    x = np.arange(len(thresh), dtype=float)
    labels = ["Locked start (bias −0.80)", "Neutral start (bias 0.00)", "Wide-open start (bias +0.80)"]
    colors = ["#7c3aed", "#dc2626", "#0f766e"]
    markers = ["v", "*", "D"]
    lstyles = [":", "-", "--"]

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.2, 6.2), dpi=180, gridspec_kw={"hspace": 0.15})
    for ax in axes:
        ax.grid(True, linestyle=":", linewidth=0.6)

    # Panel 1: Evolved open-border fraction
    axes[0].axhline(0.10, color="#0284c7", ls="--", lw=1.3, label="Static weak tipping point (p_c = 0.10)")
    for bi in range(3):
        axes[0].plot(x + (bi - 1) * 0.03, p_open[bi], color=colors[bi], lw=2.2, ls=lstyles[bi], marker=markers[bi], ms=7.0 if bi == 1 else 5.8, label=labels[bi])
    axes[0].set_ylabel("Late-run open-border\nfraction (per pair)")
    axes[0].set_ylim(-0.04, 0.96)
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.3)
    axes[0].annotate(
        "Default threshold (1.00):\nneutral (0.085) & open (0.139)\nprune near p_c; locked 0.012",
        xy=(2.0, p_open[2, 2] + 0.03),
        xytext=(1.62, 0.36),
        fontsize=8.0,
        color="#134e4a",
        bbox=dict(boxstyle="round,pad=0.26", fc="#f0fdfa", ec="#5eead4", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0, connectionstyle="arc3,rad=0.10"),
    )

    # Panel 2: 400-round survival (%)
    for bi in range(3):
        axes[1].plot(x + (bi - 1) * 0.03, surv[bi], color=colors[bi], lw=2.2, ls=lstyles[bi], marker=markers[bi], ms=7.0 if bi == 1 else 5.8)
    axes[1].set_ylabel("400-round survival\n(% of 14 runs)")
    axes[1].set_ylim(-5, 78)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{t:.2f}" for t in thresh])
    axes[1].set_xlabel("Border-opening decision threshold (31×31 oasis maps, 14 seeds/point, 400 rounds)")

    fig.suptitle("Evolving Borders Show Strong Starting-Bias Lock-In Across Decision Thresholds", y=0.995, fontsize=11.6)
    return _save_and_emit(
        fig,
        out_png,
        "plot_perc02",
        {
            "p_locked_t1": float(p_open[0, 2]),
            "p_neutral_t1": float(p_open[1, 2]),
            "p_open_t1": float(p_open[2, 2]),
            "surv_open_t1_pct": float(surv[2, 2]),
        },
    )


# ── Study 2 (Q-02): GIFT-01, GIFT-02, GIFT-03 ────────────────────────────────


def plot_gift01() -> dict:
    """GIFT-01: Unconstrained [-1,1] convex gene-norm collapse vs sign-locked stability (2 stacked 1-qty panels)."""
    out_png = FIG_DIR / "fig_gift01_norm_collapse.png"
    with h5py.File(DATA_DIR / "q02_chromodynamics.h5", "r") as f:
        alphas = f["axes/alpha"][:]
        l2_fb = np.nanmean(f["results/s2a_fb_early_gene_l2"][:, :, :], axis=(1, 2))
        surv_fb = np.mean(f["results/s2a_fb_survived"][:, :, :], axis=(1, 2)) * 100.0
        # Sign-locked matched comparison at L=32, adopt=0.60 (index 1), pooled over vis+blind (16 runs/alpha)
        l2_sl = np.nanmean(f["results/s2a_sl_early_gene_l2"][:, 1, :, :], axis=(1, 2))
        surv_sl = np.mean(f["results/s2a_sl_survived"][:, 1, :, :], axis=(1, 2)) * 100.0

    x = np.arange(len(alphas), dtype=float)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.3, 6.2), dpi=180, gridspec_kw={"hspace": 0.14})
    for ax in axes:
        ax.axvspan(1.65, 6.35, color="#fef2f2", alpha=0.72, zorder=0)
        ax.grid(True, linestyle=":", linewidth=0.6)

    axes[0].plot(x, l2_fb, color="#dc2626", lw=2.3, marker="X", ms=6.0, label="Unconstrained [-1, 1] traits (16 runs/α, 32×32)")
    axes[0].plot(x, l2_sl, color="#1d4ed8", lw=2.1, ls="--", marker="o", ms=5.0, label="Sign-locked traits control (16 runs/α, 32×32)")
    axes[0].set_ylabel("Round-30 personality\nvector norm (L2)")
    axes[0].set_ylim(0.5, 7.2)
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.3)
    axes[0].annotate(
        "Convex averaging shrinks\nnorm 3.9× (5.69 → 1.47);\nα = 1.00 clones restore 6.18",
        xy=(5, l2_fb[5] + 0.12),
        xytext=(2.55, 3.05),
        fontsize=8.0,
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.26", fc="#fff1f2", ec="#fca5a5", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )

    axes[1].plot(x, surv_fb, color="#dc2626", lw=2.3, marker="X", ms=6.0, label="Unconstrained [-1, 1] survival (1.25% across α = 0.03–0.60)")
    axes[1].plot(x, surv_sl, color="#1d4ed8", lw=2.1, ls="--", marker="o", ms=5.0, label="Sign-locked survival (matched adoption 0.60)")
    axes[1].set_ylabel("300-round survival\n(% of 16 runs)")
    axes[1].set_ylim(-5, 92)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{a:.2f}" for a in alphas])
    axes[1].set_xlabel("Gift persuasion strength α (fraction of giver personality blended per gift; shaded = collapse valley)")
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.2)

    fig.suptitle("Unconstrained Gift Blending Collapses Personality Norm and Island Survival (BT-007)", y=0.995, fontsize=11.5)
    return _save_and_emit(
        fig,
        out_png,
        "plot_gift01",
        {
            "l2_fb_a0": float(l2_fb[0]),
            "l2_fb_a03": float(l2_fb[5]),
            "l2_fb_a1": float(l2_fb[7]),
            "surv_fb_valley_pct": float(np.mean(surv_fb[2:7])),
        },
    )


def plot_gift02() -> dict:
    """GIFT-02: Signed gift persuasion fragments empires into sharper tribes (3 stacked 1-qty panels, survivors only)."""
    out_png = FIG_DIR / "fig_gift02_empire_fragmentation.png"
    with h5py.File(DATA_DIR / "q02_chromodynamics.h5", "r") as f:
        alphas = f["axes/alpha"][:]
        sv32 = f["results/s2a_sl_survived"][:, :, 0, :] == 1.0
        sv44 = f["results/s2a_l44_survived"][:, 0, :] == 1.0

        def _sm32(key: str) -> np.ndarray:
            arr = f[f"results/s2a_sl_{key}"][:, :, 0, :]
            return np.array([float(np.nanmean(arr[i][sv32[i]])) if np.any(sv32[i]) else np.nan for i in range(len(alphas))])

        def _sm44(key: str) -> np.ndarray:
            arr = f[f"results/s2a_l44_{key}"][:, 0, :]
            return np.array([float(np.nanmean(arr[i][sv44[i]])) if np.any(sv44[i]) else np.nan for i in range(len(alphas))])

        smax_32 = _sm32("S_max_share") * 100.0
        smax_44 = _sm44("S_max_share") * 100.0
        neff_32 = _sm32("N_eff")
        neff_44 = _sm44("N_eff")
        r2_32 = _sm32("color_policy_r2") * 100.0
        r2_44 = _sm44("color_policy_r2") * 100.0
        fb_32 = _sm32("falsebeard_load") * 100.0

    x = np.arange(len(alphas), dtype=float)
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.4, 7.6), dpi=180, gridspec_kw={"hspace": 0.14})
    for ax in axes:
        ax.grid(True, linestyle=":", linewidth=0.6)

    # Panel 1: Largest team share (%)
    axes[0].plot(x, smax_32, color="#1d4ed8", lw=2.3, marker="o", ms=5.2, label="32×32 sign-locked survivors (n = 4–14 of 24/α)")
    axes[0].plot(x, smax_44, color="#60a5fa", lw=1.8, ls="--", marker="s", ms=4.5, label="44×44 sign-locked survivors (n = 1–5 of 6/α)")
    axes[0].set_ylabel("Largest team share\n(% of residents)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.2)

    # Panel 2: Effective number of coexisting teams
    axes[1].plot(x, neff_32, color="#7c3aed", lw=2.3, marker="D", ms=5.0, label="32×32 survivors (3.5 → 14.0 teams)")
    axes[1].plot(x, neff_44, color="#c084fc", lw=1.8, ls="--", marker="^", ms=4.8, label="44×44 survivors (5.2 → 22.2 teams)")
    axes[1].set_ylabel("Effective teams\n(exp entropy)")
    axes[1].set_ylim(0, 26)
    axes[1].legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.2)

    # Panel 3: Team-personality alignment R^2 (%)
    axes[2].plot(x, r2_32, color="#0f766e", lw=2.3, marker="^", ms=5.2, label="32×32 survivors (impostors = 0.0% for α ≥ 0.15)")
    axes[2].plot(x, r2_44, color="#5eead4", lw=1.8, ls="--", marker="o", ms=4.5, label="44×44 survivors")
    axes[2].set_ylabel("Team-trait alignment\nR² (% variance)")
    axes[2].set_ylim(0, 102)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"{a:.2f}" for a in alphas])
    axes[2].set_xlabel("Gift persuasion strength α (300-round surviving visible islands, sign-locked bounds)")
    axes[2].legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.2)

    fig.suptitle("Under Sign-Locked Bounds, Gift Persuasion Fragments Empires Into Sharper Tribes", y=0.995, fontsize=11.6)
    return _save_and_emit(
        fig,
        out_png,
        "plot_gift02",
        {
            "smax_32_a0": float(smax_32[0]),
            "smax_32_a06": float(smax_32[6]),
            "neff_32_a06": float(neff_32[6]),
            "r2_32_a06": float(r2_32[6]),
            "falsebeard_a015_pct": float(fb_32[4]),
        },
    )


def plot_gift03() -> dict:
    """GIFT-03: Complementary CDF of 35,732 discrete schism drops (1 quantity/y-axis) + parochialism control note."""
    out_png = FIG_DIR / "fig_gift03_schism_tail_and_control.png"
    with h5py.File(DATA_DIR / "q02_chromodynamics.h5", "r") as f:
        drops = f["results/schism_avalanche_drops"][:].astype(np.int64)
    with h5py.File(DATA_DIR / "q02_parochialism_control.h5", "r") as fp:
        pi_v = fp["results/pi_excess"][:, 0, :].ravel()
        pi_b = fp["results/pi_excess"][:, 1, :].ravel()
        ok = np.isfinite(pi_v) & np.isfinite(pi_b)
        d_pi = float(np.mean(pi_v[ok] - pi_b[ok]))
        n_pairs = int(np.sum(ok))

    drops = drops[drops >= 1]
    n_tot = len(drops)
    ks = np.arange(1, int(drops.max()) + 1)
    ccdf = np.array([np.mean(drops >= k) for k in ks])

    # Exact discrete exponential MLE on k >= 1: P(X >= k) = exp(-lam * (k - 1)), lam = ln(1 + 1/(mean - 1))
    mean_d = float(np.mean(drops))
    lam = math.log(mean_d / max(1e-9, mean_d - 1.0))
    exp_ccdf = np.exp(-lam * (ks - 1))

    # Exact discrete Hurwitz-zeta tail CCDF starting at true crossover xmin = 3 (gamma = 4.01, top 22.2%, z = +11.6)
    xmin_tail = 3
    gamma_tail = 4.01
    ks_tail = ks[ks >= xmin_tail]
    p_tail = float(np.mean(drops >= xmin_tail))
    pl_ccdf = p_tail * (hurwitz_zeta(gamma_tail, ks_tail.astype(float)) / hurwitz_zeta(gamma_tail, float(xmin_tail)))

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=180)
    ax.semilogy(ks, ccdf, color="#0f766e", lw=2.4, marker="o", ms=4.8, zorder=4, label=f"Empirical betrayal splits (n = {n_tot:,} events, median ΔS = 2, p99 = 7)")
    ax.semilogy(ks, exp_ccdf, color="#1d4ed8", lw=2.0, ls="--", zorder=3, label=f"Discrete exponential fit (λ = {lam:.3f}; beats power law in body, z = −46.6)")
    ax.semilogy(ks_tail, pl_ccdf, color="#dc2626", lw=2.1, ls=":", zorder=3, label="Exact Hurwitz-zeta power law (ΔS ≥ 3, top 22.2%, γ = 4.01, z = +11.6)")

    ax.axvline(xmin_tail, color="#94a3b8", ls="-.", lw=1.1, zorder=1)
    ax.set_xlabel("Coalition drop size ΔS (members lost in a single betrayal split, 32×32 & 44×44 islands)")
    ax.set_ylabel("Survival fraction P(split drop ≥ ΔS)")
    ax.set_xlim(0.5, 28)
    ax.set_ylim(2e-5, 1.4)
    ax.grid(True, which="both", linestyle=":", linewidth=0.55)
    ax.legend(loc="upper right", frameon=True, framealpha=0.96, fontsize=8.2)

    ax.annotate(
        f"Paired color-blind control\n(28×28, n = {n_pairs} pairs):\n"
        f"ΔΠ = {d_pi:+.3f} (p = 0.534, NS);\n"
        "local clustering drives bias",
        xy=(14.5, 1.5e-4),
        xytext=(1.1, 4.2e-5),
        fontsize=7.8,
        color="#334155",
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#cbd5e1", lw=0.9, alpha=1.0),
    )

    ax.set_title("Betrayal Splits Follow an Exponential Body With a Steep Finite-Variance Tail", pad=10)
    return _save_and_emit(
        fig,
        out_png,
        "plot_gift03",
        {"n_schism_events": n_tot, "exp_lambda": lam, "delta_pi_paired": d_pi, "n_pairs": n_pairs},
    )


# ── Study 3 (Q-03): SPEC-01 & SPEC-02 ────────────────────────────────────────


def plot_spec01() -> dict:
    """SPEC-01: Identical clones stay one isotropic Trader cloud vs standing-variation lineages (2 stacked 1-qty panels)."""
    out_png = FIG_DIR / "fig_spec01_clones_vs_standing_variation.png"
    with h5py.File(DATA_DIR / "q03_branching_rps.h5", "r") as fp, h5py.File(DATA_DIR / "q03_monomorphic_followup.h5", "r") as fm:
        sigs = fp["axes/mutation_sigma"][:]
        sv_p = fp["results/s3a_survived"][1] == 1.0
        sv_m31 = fm["results/mono_survived"][0] == 1.0
        sv_m24 = fm["results/mono_survived"][1] == 1.0
        sv_40 = fp["results/s3b_l48_survived"][1] == 1.0

        def _pm(k: str) -> np.ndarray:
            arr = fp[f"results/s3a_{k}"][1]
            return np.array([float(np.nanmean(arr[i][sv_p[i]])) for i in range(len(sigs))])

        def _mm(arr3: np.ndarray, sv3: np.ndarray) -> np.ndarray:
            return np.array([float(np.nanmean(arr3[i][sv3[i]])) for i in range(len(sigs))])

        fst_p = _pm("fst_clear")
        fst_m31 = _mm(fm["results/mono_fst_clear"][0], sv_m31)
        fst_m24 = _mm(fm["results/mono_fst_clear"][1], sv_m24)
        fst_40 = float(np.nanmean(fp["results/s3b_l48_fst_clear"][1][sv_40]))

        pr_p = _pm("pr_gene")
        pr_m31 = _mm(fm["results/mono_pr_gene"][0], sv_m31)
        pr_m24 = _mm(fm["results/mono_pr_gene"][1], sv_m24)
        pr_40 = float(np.nanmean(fp["results/s3b_l48_pr_gene"][1][sv_40]))

    x = np.arange(len(sigs), dtype=float)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.3, 6.2), dpi=180, gridspec_kw={"hspace": 0.14})
    for ax in axes:
        ax.grid(True, linestyle=":", linewidth=0.6)

    # Panel 1: Genetic divergence F_ST
    axes[0].plot(x, fst_p, color="#1d4ed8", lw=2.3, marker="s", ms=5.5, label="Diverse founders (31×31 survivors, n = 11–14 of 30/σ)")
    axes[0].scatter([2.06], [fst_40], color="#1d4ed8", marker="*", s=140, ec="white", lw=0.7, zorder=6, label="Diverse founders (40×40 at σ = 0.16, 13/18 survivors)")
    axes[0].plot(x, fst_m31, color="#0f766e", lw=2.0, ls="--", marker="o", ms=5.0, mfc="white", label="Identical clones (31×31, 24/24 survival/σ, F_ST ≈ 0.00005)")
    axes[0].plot(x, fst_m24, color="#94a3b8", lw=1.6, ls=":", marker="^", ms=4.5, mfc="white", label="Identical clones (24×24, 24/24 survival/σ, F_ST ≈ 0.00010)")
    axes[0].set_ylabel("Border-isolated genetic\ndivergence (F_ST)")
    axes[0].set_ylim(-0.015, 0.22)
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.0)

    # Panel 2: Gene-space PCA effective dimension (PR, max 10)
    axes[1].plot(x, pr_m31, color="#0f766e", lw=2.0, ls="--", marker="o", ms=5.0, mfc="white", label="Identical clones (31×31, flat ~9.86 = isotropic drift)")
    axes[1].plot(x, pr_m24, color="#94a3b8", lw=1.6, ls=":", marker="^", ms=4.5, mfc="white", label="Identical clones (24×24, flat ~9.77)")
    axes[1].plot(x, pr_p, color="#7c3aed", lw=2.3, marker="D", ms=5.2, label="Diverse founders (31×31, selection-compressed)")
    axes[1].scatter([2.06], [pr_40], color="#7c3aed", marker="*", s=140, ec="white", lw=0.7, zorder=6, label="Diverse founders (40×40 at σ = 0.16)")
    axes[1].set_ylabel("Gene-space effective\ndimension (PCA PR, max 10)")
    axes[1].set_ylim(2.5, 10.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{s:.2f}" for s in sigs])
    axes[1].set_xlabel("Birth mutation step size σ (450 rounds, oasis maps, pooled across 3 raid-loot levels)")
    axes[1].legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

    fig.suptitle("Identical Clones Drift Isotropically Without Splitting While Diverse Founders Keep Lineages", y=0.995, fontsize=11.4)
    return _save_and_emit(
        fig,
        out_png,
        "plot_spec01",
        {"fst_poly_31": float(np.mean(fst_p)), "fst_mono_31": float(np.mean(fst_m31)), "fst_poly_40": fst_40, "pr_mono_31": float(np.mean(pr_m31))},
    )


def plot_spec02() -> dict:
    """SPEC-02: Diverse lineages cluster above neutral drift yet lack three-way RPS cycles (2 stacked 1-qty panels)."""
    out_png = FIG_DIR / "fig_spec02_no_rps_spirals.png"
    with h5py.File(DATA_DIR / "q03_branching_rps.h5", "r") as fp, h5py.File(DATA_DIR / "q03_monomorphic_followup.h5", "r") as fm:
        sigs = fp["axes/mutation_sigma"][:]
        sv_p = fp["results/s3a_survived"][1] == 1.0
        sv_m31 = fm["results/mono_survived"][0] == 1.0
        sv_40 = fp["results/s3b_l48_survived"][1] == 1.0

        def _pm(k: str) -> np.ndarray:
            arr = fp[f"results/s3a_{k}"][1]
            return np.array([float(np.nanmean(arr[i][sv_p[i]])) for i in range(len(sigs))])

        sil_p = _pm("sil_beh")
        sil_null = _pm("null_sil_beh")
        sil_40 = float(np.nanmean(fp["results/s3b_l48_sil_beh"][1][sv_40]))
        rps_p = _pm("rps_3cycle")
        rps_m = np.array([float(np.nanmean(fm["results/mono_rps_3cycle"][0][i][sv_m31[i]])) for i in range(len(sigs))])
        rps_40 = float(np.nanmean(fp["results/s3b_l48_rps_3cycle"][1][sv_40]))

    x = np.arange(len(sigs), dtype=float)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.3, 6.2), dpi=180, gridspec_kw={"hspace": 0.14})
    for ax in axes:
        ax.grid(True, linestyle=":", linewidth=0.6)

    # Panel 1: Behavioral cluster separation (silhouette)
    axes[0].plot(x, sil_p, color="#0f766e", lw=2.3, marker="o", ms=5.5, label="Diverse founders (31×31 survivors, n = 11–14 of 30/σ)")
    axes[0].scatter([2.06], [sil_40], color="#0f766e", marker="*", s=140, ec="white", lw=0.7, zorder=6, label="Diverse founders (40×40 at σ = 0.16, 13/18 survivors)")
    axes[0].plot(x, sil_null, color="#64748b", lw=1.8, ls=":", marker="s", ms=4.5, label="Matched neutral random-drift null (31×31)")
    axes[0].set_ylabel("Behavioral cluster\nseparation (silhouette)")
    axes[0].set_ylim(0.05, 0.44)
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.2)

    # Panel 2: Three-way RPS cycle circulation
    axes[1].plot(x, rps_p, color="#dc2626", lw=2.3, marker="^", ms=5.5, label="Diverse founders (31×31 survivors)")
    axes[1].scatter([2.06], [rps_40], color="#dc2626", marker="*", s=140, ec="white", lw=0.7, zorder=6, label="Diverse founders (40×40 at σ = 0.16: RPS = 0.006)")
    axes[1].plot(x, rps_m, color="#94a3b8", lw=1.8, ls="--", marker="o", ms=4.5, mfc="white", label="Identical clones (31×31, identically 0.000)")
    axes[1].set_ylabel("Three-way RPS cycle\nflux (fraction of turnover)")
    axes[1].set_ylim(-0.01, 0.12)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{s:.2f}" for s in sigs])
    axes[1].set_xlabel("Birth mutation step size σ (450 rounds, oasis maps, pooled across 3 raid-loot levels)")
    axes[1].legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.2)
    axes[1].annotate(
        "On 40×40 maps, 3-role vortices are\nsuppressed below random shuffling\n(0.61× null across n = 6 testable runs)",
        xy=(2.06, rps_40),
        xytext=(0.15, 0.042),
        fontsize=8.0,
        color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.26", fc="#fff1f2", ec="#fca5a5", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )

    fig.suptitle("Diverse Lineages Stay Clustered Above Drift Yet Lack Three-Way RPS Cycles", y=0.995, fontsize=11.6)
    return _save_and_emit(
        fig,
        out_png,
        "plot_spec02",
        {"sil_poly_31": float(np.mean(sil_p)), "sil_poly_40": sil_40, "rps_poly_31": float(np.mean(rps_p)), "rps_poly_40": rps_40},
    )


# ── Study 4 (Q-04): LRN-01, LRN-02, LRN-03 ───────────────────────────────────


def plot_lrn01() -> dict:
    """LRN-01: Single-axis survival phase boundary vs learning speed across reward horizons (Stage 4B)."""
    out_png = FIG_DIR / "fig_lrn01_horizon_survival.png"
    with h5py.File(DATA_DIR / "q04_learning_vs_greed.h5", "r") as f, h5py.File(DATA_DIR / "q04_action_rates.h5", "r") as fa:
        lrs = f["axes/learning_rate"][:]
        s4b = f["results/s4b_survived"][:]
        none_a0 = float(np.mean(f["results/s4a_survived"][0, 0, 0, :])) * 100.0
        b_myo = np.mean(s4b[0, 0], axis=1) * 100.0
        b_kin = np.mean(s4b[0, 1], axis=1) * 100.0
        b_mul = np.mean(s4b[0, 2], axis=1) * 100.0
        l_myo = np.mean(s4b[1, 0], axis=1) * 100.0
        l_kin = np.mean(s4b[1, 1], axis=1) * 100.0
        l_mul = np.mean(s4b[1, 2], axis=1) * 100.0
        atk_b_myo = float(np.nanmean(fa["results/attack_per_cap"][1]))
        atk_b_kin = float(np.nanmean(fa["results/attack_per_cap"][2]))
        atk_b_mul = float(np.nanmean(fa["results/attack_per_cap"][3]))

    x = np.arange(len(lrs), dtype=float)
    fig, ax = plt.subplots(figsize=(8.6, 5.5), dpi=180)
    ax.axvspan(2.65, 4.35, color="#fef2f2", alpha=0.72, zorder=0, label="Fast short-sighted collapse zone (0/40 short-sighted survivors at η ≥ 0.12)")
    ax.axhline(none_a0, color="#64748b", ls=":", lw=1.8, zorder=1, label=f"No lifetime learning baseline ({none_a0:.0f}%, 4/10 runs at α = 0)")

    ax.plot(x - 0.04, b_kin, color="#0f766e", lw=2.3, marker="o", ms=6.0, zorder=5, label="Parent-credit reward, reset at birth (26/50 pooled)")
    ax.plot(x - 0.02, b_mul, color="#7c3aed", lw=2.2, marker="^", ms=6.0, zorder=5, label="Parent-credit + multi-round trace, reset at birth (24/50)")
    ax.plot(x + 0.02, l_kin, color="#1d4ed8", lw=2.0, ls="--", marker="s", ms=5.4, zorder=4, label="Parent-credit reward, inherited habits (20/50)")
    ax.plot(x + 0.04, l_mul, color="#15803d", lw=2.1, ls="-.", marker="D", ms=5.4, zorder=4, label="Parent-credit + multi-round trace, inherited habits (26/50)")
    ax.plot(x - 0.03, b_myo, color="#dc2626", lw=2.2, ls="--", marker="X", ms=6.2, zorder=5, label="Short-sighted self-reward, reset at birth (6/50)")
    ax.plot(x + 0.03, l_myo, color="#991b1b", lw=2.0, ls=":", marker="v", ms=5.8, zorder=5, label="Short-sighted self-reward, inherited habits (2/50)")

    ax.annotate(
        f"Short-sighted reward\nhurts birth & gifts;\nBaldwin raids {atk_b_myo:.2f} vs\n{atk_b_mul:.2f}–{atk_b_kin:.2f} (n=10, p≤0.02)",
        xy=(2.97, 2.2),
        xytext=(2.48, 17.5),
        fontsize=7.6,
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.23", fc="#fff1f2", ec="#fca5a5", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1, connectionstyle="arc3,rad=-0.08"),
    )
    ax.annotate(
        "Traces overshoot\n(10% at η = 0.25)",
        xy=(3.98, b_mul[4] + 2.2),
        xytext=(3.72, 24.5),
        fontsize=7.6,
        color="#5b21b6",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f5f3ff", ec="#c4b5fd", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0, connectionstyle="arc3,rad=-0.08"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{lr:g}" for lr in lrs])
    ax.set_xlim(-0.35, 4.48)
    ax.set_ylim(-5, 96)
    ax.set_xlabel("Within-lifetime learning speed η (31×31 oasis maps, α = 0, unconstrained genes, 10 paired seeds/point)")
    ax.set_ylabel("350-round island survival (% of 10 paired runs)")
    ax.grid(True, linestyle=":", linewidth=0.6)
    ax.set_title("Short-Sighted Learning Collapses Fast Learners While Parent-Credit Rescues Survival", pad=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=7.9, frameon=True, framealpha=0.95, ncol=2)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    return _save_and_emit(
        fig,
        out_png,
        "plot_lrn01",
        {"b_myo_pct": float(np.mean(b_myo)), "b_kin_pct": float(np.mean(b_kin)), "l_myo_pct": float(np.mean(l_myo)), "l_mul_pct": float(np.mean(l_mul))},
    )


def plot_lrn02() -> dict:
    """LRN-02: Baldwin genetic assimilation — early vs late adult drift and innate cooperation (2 stacked 1-qty panels)."""
    out_png = FIG_DIR / "fig_lrn02_baldwin_assimilation.png"
    with h5py.File(DATA_DIR / "q04_learning_vs_greed.h5", "r") as f:
        s4a_sv = f["results/s4a_survived"][0, 0] == 1.0  # none baseline (n=12)
        s4b_sv = f["results/s4b_survived"][:]  # (2, 3, 5, 10)

        groups = [
            ("No learning\n(n=12, 4A)", f["results/s4a_early_plasticity_l2"][0, 0][s4a_sv], f["results/s4a_late_plasticity_l2"][0, 0][s4a_sv], f["results/s4a_early_innate_coop"][0, 0][s4a_sv], f["results/s4a_late_innate_coop"][0, 0][s4a_sv]),
            ("Reset at birth\nParent-credit\n(n=26)", f["results/s4b_early_plasticity_l2"][0, 1][s4b_sv[0, 1] == 1.0], f["results/s4b_late_plasticity_l2"][0, 1][s4b_sv[0, 1] == 1.0], f["results/s4b_early_innate_coop"][0, 1][s4b_sv[0, 1] == 1.0], f["results/s4b_late_innate_coop"][0, 1][s4b_sv[0, 1] == 1.0]),
            ("Reset at birth\nParent+trace\n(n=24)", f["results/s4b_early_plasticity_l2"][0, 2][s4b_sv[0, 2] == 1.0], f["results/s4b_late_plasticity_l2"][0, 2][s4b_sv[0, 2] == 1.0], f["results/s4b_early_innate_coop"][0, 2][s4b_sv[0, 2] == 1.0], f["results/s4b_late_innate_coop"][0, 2][s4b_sv[0, 2] == 1.0]),
            ("Inherited\nParent-credit\n(n=20)", f["results/s4b_early_plasticity_l2"][1, 1][s4b_sv[1, 1] == 1.0], f["results/s4b_late_plasticity_l2"][1, 1][s4b_sv[1, 1] == 1.0], f["results/s4b_early_innate_coop"][1, 1][s4b_sv[1, 1] == 1.0], f["results/s4b_late_innate_coop"][1, 1][s4b_sv[1, 1] == 1.0]),
            ("Inherited\nParent+trace\n(n=26)", f["results/s4b_early_plasticity_l2"][1, 2][s4b_sv[1, 2] == 1.0], f["results/s4b_late_plasticity_l2"][1, 2][s4b_sv[1, 2] == 1.0], f["results/s4b_early_innate_coop"][1, 2][s4b_sv[1, 2] == 1.0], f["results/s4b_late_innate_coop"][1, 2][s4b_sv[1, 2] == 1.0]),
        ]

    ep = [float(np.nanmean(g[1])) for g in groups]
    lp = [float(np.nanmean(g[2])) for g in groups]
    ec = [float(np.nanmean(g[3])) for g in groups]
    lc = [float(np.nanmean(g[4])) for g in groups]
    ep_se = [float(np.nanstd(g[1], ddof=1) / np.sqrt(np.sum(np.isfinite(g[1])))) for g in groups]
    lp_se = [float(np.nanstd(g[2], ddof=1) / np.sqrt(np.sum(np.isfinite(g[2])))) for g in groups]
    ec_se = [float(np.nanstd(g[3], ddof=1) / np.sqrt(np.sum(np.isfinite(g[3])))) for g in groups]
    lc_se = [float(np.nanstd(g[4], ddof=1) / np.sqrt(np.sum(np.isfinite(g[4])))) for g in groups]

    x = np.arange(len(groups), dtype=float)
    w = 0.34
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.4, 6.4), dpi=180, gridspec_kw={"hspace": 0.14})
    for ax in axes:
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6)

    # Panel 1: Adult habit adjustment norm (early vs late)
    axes[0].bar(x - w / 2, ep, w, yerr=ep_se, capsize=3, color="#93c5fd", edgecolor="#1d4ed8", lw=0.9, label="Early generations (rounds 50–100)")
    axes[0].bar(x + w / 2, lp, w, yerr=lp_se, capsize=3, color="#1d4ed8", edgecolor="#1e3a8a", lw=0.9, label="Late generations (rounds 250–350)")
    axes[0].set_ylabel("Adult habit drift\n(||g_adult − g_birth||)")
    axes[0].set_ylim(0, 1.04)
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.3)
    axes[0].text(1.0, ep[1] + ep_se[1] + 0.03, "−54%\n(p=3e−8)", ha="center", fontsize=7.8, color="#1e3a8a")
    axes[0].text(2.0, ep[2] + ep_se[2] + 0.03, "−69%\n(p=2e−7)", ha="center", fontsize=7.8, color="#1e3a8a")
    axes[0].text(3.0, ep[3] + ep_se[3] + 0.03, "−60%\n(p=2e−6)", ha="center", fontsize=7.8, color="#1e3a8a")
    axes[0].text(4.0, ep[4] + ep_se[4] + 0.03, "−74%\n(p=3e−8)", ha="center", fontsize=7.8, color="#1e3a8a")

    # Panel 2: Born-in cooperation score (early vs late)
    axes[1].axhline(0.0, color="#94a3b8", ls="--", lw=1.0)
    axes[1].bar(x - w / 2, ec, w, yerr=ec_se, capsize=3, color="#99f6e4", edgecolor="#0f766e", lw=0.9, label="Early generations (rounds 50–100)")
    axes[1].bar(x + w / 2, lc, w, yerr=lc_se, capsize=3, color="#0f766e", edgecolor="#134e4a", lw=0.9, label="Late generations (rounds 250–350)")
    axes[1].set_ylabel("Born-in cooperation\nscore (innate genes)")
    axes[1].set_ylim(-0.22, 0.52)
    axes[1].legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([g[0] for g in groups], fontsize=8.6)
    axes[1].set_xlabel("350-round 31×31 survivors (4B α = 0; 4A none pooled across α; mean ± SE)")
    axes[1].text(0.0, max(ec[0] + ec_se[0], lc[0] + lc_se[0]) + 0.02, "NS\n(p=0.68)", ha="center", fontsize=7.6, color="#475569")
    axes[1].text(1.0, max(ec[1] + ec_se[1], lc[1] + lc_se[1]) + 0.02, "+0.070\n(p=0.044)", ha="center", fontsize=7.6, color="#115e59")
    axes[1].text(2.0, max(ec[2] + ec_se[2], lc[2] + lc_se[2]) + 0.02, "+0.114\n(p=0.029)", ha="center", fontsize=7.6, color="#115e59")
    axes[1].text(3.0, max(ec[3] + ec_se[3], lc[3] + lc_se[3]) + 0.02, "+0.086\n(p=0.083)", ha="center", fontsize=7.6, color="#115e59")
    axes[1].text(4.0, max(ec[4] + ec_se[4], lc[4] + lc_se[4]) + 0.02, "+0.150\n(p=0.005)", ha="center", fontsize=7.6, color="#115e59")

    fig.suptitle("Genetic Assimilation: Adult Habit Drift Shrinks While Born-In Cooperation Rises", y=0.995, fontsize=11.5)
    return _save_and_emit(
        fig,
        out_png,
        "plot_lrn02",
        {"bk_plast_drop_pct": (1.0 - lp[1] / ep[1]) * 100.0, "bm_plast_drop_pct": (1.0 - lp[2] / ep[2]) * 100.0, "bk_coop_gain": lc[1] - ec[1], "bm_coop_gain": lc[2] - ec[2]},
    )


def plot_lrn03() -> dict:
    """LRN-03: Sign-locked Rogers' Paradox check — surviving population vs per-resident wealth (2 stacked 1-qty panels)."""
    out_png = FIG_DIR / "fig_lrn03_rogers_paradox.png"
    with h5py.File(DATA_DIR / "q04_learning_vs_greed.h5", "r") as f:
        alphas = f["axes/alpha_4c"][:]
        s4c_sv = f["results/s4c_locked_survived"][:]
        s4c_n = f["results/s4c_locked_end_pop"][:]
        s4c_w = f["results/s4c_locked_mean_wealth"][:]

    idx7 = [(0, 0), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
    n_means, n_ses, w_means, w_ses, counts, surv_pcts = [], [], [], [], [], []
    for ai in range(len(alphas)):
        svs = np.concatenate([s4c_sv[mi, ri, ai] for mi, ri in idx7])
        ns = np.concatenate([s4c_n[mi, ri, ai] for mi, ri in idx7])
        ws = np.concatenate([s4c_w[mi, ri, ai] for mi, ri in idx7])
        m = (svs == 1.0) & np.isfinite(ns) & np.isfinite(ws)
        k = int(np.sum(m))
        counts.append(k)
        surv_pcts.append(float(np.mean(svs)) * 100.0)
        n_means.append(float(np.mean(ns[m])))
        n_ses.append(float(np.std(ns[m], ddof=1) / np.sqrt(k)))
        w_means.append(float(np.mean(ws[m])))
        w_ses.append(float(np.std(ws[m], ddof=1) / np.sqrt(k)))

    x = np.arange(len(alphas), dtype=float)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.8, 6.0), dpi=180, gridspec_kw={"hspace": 0.16})
    for ax in axes:
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6)

    # Panel 1: Surviving population
    axes[0].bar(x, n_means, 0.48, yerr=n_ses, capsize=4, color=["#0f766e", "#f59e0b", "#dc2626"], alpha=0.88, edgecolor="#1e293b", lw=0.9)
    axes[0].set_ylabel("Surviving population\n(residents at round 350)")
    axes[0].set_ylim(0, 480)
    for i in range(len(alphas)):
        axes[0].text(x[i], n_means[i] + n_ses[i] + 14, f"{n_means[i]:.0f}\n(surv {surv_pcts[i]:.1f}%, n={counts[i]}/56)", ha="center", fontsize=8.1, color="#1e293b")
    axes[0].annotate("Significant drop\n(α = 0 vs 0.15: MWU p = 0.015)", xy=(2, n_means[2] + 62), xytext=(0.95, 415), fontsize=8.1, color="#991b1b", bbox=dict(boxstyle="round,pad=0.25", fc="#fff1f2", ec="#fca5a5", lw=0.85))

    # Panel 2: Per-resident wealth (non-significant crowding-relief uptick)
    axes[1].bar(x, w_means, 0.48, yerr=w_ses, capsize=4, color=["#64748b", "#94a3b8", "#cbd5e1"], edgecolor="#1e293b", lw=0.9)
    axes[1].set_ylabel("Per-resident wealth\n(supplies + health)")
    axes[1].set_ylim(0, 232)
    for i in range(len(alphas)):
        axes[1].text(x[i], w_means[i] + w_ses[i] + 6, f"{w_means[i]:.1f}", ha="center", fontsize=8.4, color="#1e293b")
    axes[1].annotate("Non-significant crowding relief (MWU p = 0.224);\ntotal island biomass trends down 34% (p = 0.077)", xy=(2, w_means[2] + 22), xytext=(0.05, 185), fontsize=8.0, color="#334155", bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.85))

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"α = {a:.2f}" for a in alphas])
    axes[1].set_xlabel("Gift persuasion α (31×31 sign-locked oasis maps, 7 learning modes pooled, mean ± SE)")

    fig.suptitle("Spatial Rogers' Paradox: Signed Gift Persuasion Shrinks Surviving Populations", y=0.995, fontsize=11.5)
    return _save_and_emit(
        fig,
        out_png,
        "plot_lrn03",
        {"pop_a0": n_means[0], "pop_a15": n_means[2], "wealth_a0": w_means[0], "wealth_a15": w_means[2]},
    )


DISPATCH = {
    "PERC-01": plot_perc01,
    "PERC-02": plot_perc02,
    "GIFT-01": plot_gift01,
    "GIFT-02": plot_gift02,
    "GIFT-03": plot_gift03,
    "SPEC-01": plot_spec01,
    "SPEC-02": plot_spec02,
    "LRN-01": plot_lrn01,
    "LRN-02": plot_lrn02,
    "LRN-03": plot_lrn03,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 1-quantity-per-y-axis atomic Wave 1 figures (--plot-only)")
    parser.add_argument("--claim", required=True, choices=sorted(DISPATCH.keys()))
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    DISPATCH[args.claim]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
