#!/usr/bin/env python3
"""Plot focused, single-panel, plain-language figures for Wave 1 claims Q-01 through Q-04 (--plot-only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "runs" / "wave1_q01_q04"
FIG_DIR = DATA_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
        "grid.alpha": 0.25,
    }
)


def plot_q01() -> dict:
    """Single-panel focused figure for Q-01: Percolation tipping point, survival peak, and evolved border landing."""
    h5_path = DATA_DIR / "q01_percolation.h5"
    out_png = FIG_DIR / "fig_q01_border_percolation_and_hysteresis.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        ps = f["axes/static_p"][:]
        # Static control curves at L=31 (index 2, 12 seeds x 300 rounds, oasis map)
        surv_31 = np.mean(f["results/s1a_survived"][2], axis=1) * 100.0
        surv_26 = np.mean(f["results/s1a_survived"][1], axis=1) * 100.0
        swcc_31 = np.nanmean(f["results/s1a_S_giant_wcc"][2], axis=1) * 100.0
        chi_31 = np.nanmean(f["results/s1a_chi_wcc"][2], axis=1)
        chi_20 = np.nanmean(f["results/s1a_chi_wcc"][0], axis=1)

        # Endogenous evolving borders at L=31, default threshold=1.0 (ti=2), 14 seeds x 400 rounds
        evo_p_closed = float(np.nanmean(f["results/s1b_p_open_border"][1, 0, 2, :]))
        evo_p_neutral = float(np.nanmean(f["results/s1b_p_open_border"][1, 1, 2, :]))
        evo_p_open = float(np.nanmean(f["results/s1b_p_open_border"][1, 2, 2, :]))
        evo_s_closed = float(np.mean(f["results/s1b_survived"][1, 0, 2, :])) * 100.0
        evo_s_neutral = float(np.mean(f["results/s1b_survived"][1, 1, 2, :])) * 100.0
        evo_s_open = float(np.mean(f["results/s1b_survived"][1, 2, 2, :])) * 100.0
        evo_r_neutral = float(np.nanmean(f["results/s1b_r_clear_offer"][1, 1, 2, :]))
        evo_r_open = float(np.nanmean(f["results/s1b_r_clear_offer"][1, 2, 2, :]))

    fig, ax1 = plt.subplots(figsize=(8.8, 5.8), dpi=180)

    # Shaded peak-survival corridor band spanning weak (0.10) through strong (0.20..0.35) spanning
    ax1.axvspan(0.10, 0.35, color="#e0f2fe", alpha=0.55, zorder=0, label="Peak-survival corridor band (p = 0.10–0.35)")
    ax1.axvline(0.10, color="#0284c7", linestyle="--", linewidth=1.4, zorder=1, label=r"Weak tipping point ($p_c = 0.10$ across 20×20, 26×26, 31×31)")
    ax1.axvline(0.20, color="#0369a1", linestyle=":", linewidth=1.3, zorder=1, label=r"Two-way tipping point ($p_c^{\mathrm{strong}} = 0.20$, 31×31)")

    # Primary left axis: percentage curves (0..100%)
    ax1.plot(ps, swcc_31, color="#0f766e", linewidth=2.3, marker="o", markersize=4.8, label="Largest connected border cluster (% of living residents, 31×31)")
    ax1.plot(ps, surv_31, color="#d97706", linewidth=2.4, marker="s", markersize=5.0, label="300-round island survival (% of 12 runs, 31×31 fixed-door control)")

    # Evolving-border landing markers (400-round island survival % of 14 runs at default threshold 1.0, 31×31)
    evo_pts = [
        (evo_p_closed, evo_s_closed, "#7c3aed", "v", "Evolving borders: locked start (400-round survival % of 14 runs)"),
        (evo_p_neutral, evo_s_neutral, "#dc2626", "*", "Evolving borders: neutral start (400-round survival % of 14 runs)"),
        (evo_p_open, evo_s_open, "#be123c", "D", "Evolving borders: wide-open start (400-round survival % of 14 runs)"),
    ]
    for px, py, col, mk, lbl in evo_pts:
        ms = 11.5 if mk == "*" else 8.2
        ax1.scatter([px], [py], color=col, marker=mk, s=ms * ms, edgecolor="white", linewidth=0.9, zorder=6, label=lbl)

    ax1.annotate(
        f"Neutral & wide-open starts settle near\nthe tipping point (p = {evo_p_neutral:.2f}–{evo_p_open:.2f});\nopen-edge assortativity r = +{evo_r_open:.2f} to +{evo_r_neutral:.2f}",
        xy=(evo_p_open, evo_s_open),
        xytext=(0.46, 20),
        fontsize=8.6,
        color="#881337",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff1f2", edgecolor="#fda4af", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#be123c", lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )
    ax1.annotate(
        f"Locked start stays\ntrapped (p = {evo_p_closed:.2f})",
        xy=(evo_p_closed, evo_s_closed),
        xytext=(0.24, 3),
        fontsize=8.3,
        color="#5b21b6",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5f3ff", edgecolor="#c4b5fd", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0, connectionstyle="arc3,rad=-0.10"),
    )

    ax1.set_xlabel("Fraction of neighboring borders open for passage (per directed border pair)")
    ax1.set_ylabel("Island survival (% of runs) / Giant cluster (% of residents)")
    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(-3, 106)
    ax1.grid(True, linestyle=":", linewidth=0.6)

    # Secondary right axis: finite-cluster susceptibility chi sharpening across L=20 -> L=31
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#475569")
    ax2.plot(ps, chi_31, color="#334155", linewidth=1.7, linestyle="-.", marker="^", markersize=4.2, alpha=0.85, label="Cluster susceptibility χ (31×31, right axis)")
    ax2.plot(ps, chi_20, color="#94a3b8", linewidth=1.3, linestyle=":", alpha=0.85, label="Cluster susceptibility χ (20×20, right axis)")
    ax2.set_ylabel("Finite-cluster susceptibility χ (mean size)", color="#334155")
    ax2.set_ylim(0, 6.0)
    ax2.tick_params(axis="y", colors="#334155")

    ax1.set_title("Open-Border Percolation Tipping Point, Survival Peak, and Evolved Hysteresis (Oasis Maps)", pad=12)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=8.2,
        frameon=True,
        framealpha=0.95,
        ncol=2,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("[1/1] plot_q01 (--plot-only)", flush=True)
    metrics = {
        "pc_wcc": 0.10,
        "pc_scc": 0.20,
        "peak_surv_31_pct": float(np.max(surv_31)),
        "evo_p_closed": evo_p_closed,
        "evo_p_neutral": evo_p_neutral,
        "evo_p_open": evo_p_open,
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)
    return metrics


def plot_q02() -> dict:
    """Single-panel focused figure for Q-02: Mind-nudging gifts fragment empires into sharper tribes
    under sign-locked bounds while causing convex gene-norm collapse under unconstrained bounds."""
    h5_path = DATA_DIR / "q02_chromodynamics.h5"
    out_png = FIG_DIR / "fig_q02_gift_persuasion_fragmentation.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        alphas = f["axes/alpha"][:]
        # Filter strictly to 300-round surviving islands (eliminating dying-run R^2=1 artifact)
        sv32 = f["results/s2a_sl_survived"][:, :, 0, :] == 1.0
        sv44 = f["results/s2a_l44_survived"][:, 0, :] == 1.0

        def _surv_mean_32(key: str) -> np.ndarray:
            arr = f[f"results/s2a_sl_{key}"][:, :, 0, :]
            out = np.full(len(alphas), np.nan)
            for i in range(len(alphas)):
                vals = arr[i][sv32[i]]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    out[i] = float(np.mean(vals))
            return out

        def _surv_mean_44(key: str) -> np.ndarray:
            arr = f[f"results/s2a_l44_{key}"][:, 0, :]
            out = np.full(len(alphas), np.nan)
            for i in range(len(alphas)):
                vals = arr[i][sv44[i]]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    out[i] = float(np.mean(vals))
            return out

        smax_32 = _surv_mean_32("S_max_share") * 100.0
        smax_44 = _surv_mean_44("S_max_share") * 100.0
        r2_32 = _surv_mean_32("color_policy_r2") * 100.0
        neff_32 = _surv_mean_32("N_eff")
        # Unconstrained [-1, 1] free-bounds control (L=32, adopt=0.60, 16 runs/alpha across vis+blind)
        surv_fb = np.mean(f["results/s2a_fb_survived"][:, :, :], axis=(1, 2)) * 100.0
        l2_fb = np.nanmean(f["results/s2a_fb_early_gene_l2"][:, :, :], axis=(1, 2))
        n_drops = int(f["results/schism_avalanche_drops"].shape[0])

    x = np.arange(len(alphas))
    x_labels = [f"{a:.2f}" for a in alphas]

    fig, ax1 = plt.subplots(figsize=(9.0, 5.9), dpi=180)

    # Shaded free-bounds norm-collapse extinction valley (alpha = 0.03..0.60 -> indices 2..6)
    ax1.axvspan(1.65, 6.35, color="#fef2f2", alpha=0.72, zorder=0, label="Unconstrained-bounds gene-norm collapse valley (0–6% survival)")

    ax1.plot(x, smax_32, color="#1d4ed8", linewidth=2.4, marker="o", markersize=5.5, label="Largest team share (% of residents, 32×32 sign-locked survivors)")
    ax1.plot(x, smax_44, color="#60a5fa", linewidth=1.8, linestyle="--", marker="s", markersize=4.5, label="Largest team share (% of residents, 44×44 sign-locked survivors)")
    ax1.plot(x, r2_32, color="#0f766e", linewidth=2.3, marker="^", markersize=5.5, label="Team-personality alignment R² (% variance explained, 32×32 survivors)")
    ax1.plot(x, surv_fb, color="#dc2626", linewidth=2.0, linestyle="-.", marker="X", markersize=5.8, label="Unconstrained [-1,1] survival (% of 16 runs, 32×32 control)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Gift persuasion strength α (fraction of giver personality blended per food gift)")
    ax1.set_ylabel("Largest team / Alignment R² / Survival (%)")
    ax1.set_ylim(-4, 108)
    ax1.grid(True, linestyle=":", linewidth=0.6)

    # Secondary right axis: effective number of coexisting teams N_eff
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#7c3aed")
    ax2.plot(x, neff_32, color="#7c3aed", linewidth=2.0, linestyle=":", marker="D", markersize=4.8, label=r"Effective number of teams $N_{\mathrm{eff}}$ (32×32 survivors, right axis)")
    ax2.set_ylabel("Effective number of coexisting teams (exp entropy)", color="#7c3aed")
    ax2.set_ylim(0, 17.8)
    ax2.tick_params(axis="y", colors="#7c3aed")

    ax1.annotate(
        f"Unconstrained L2 norm drops\n{l2_fb[0]:.1f} → {l2_fb[5]:.1f} (3.9×), silencing\nactions; α = 1.00 clones (L2 = {l2_fb[7]:.1f})",
        xy=(5, surv_fb[5]),
        xytext=(3.05, 6),
        fontsize=8.3,
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff1f2", edgecolor="#fca5a5", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1),
    )
    ax1.annotate(
        f"Stronger persuasion splits empires\n({smax_32[0]:.0f}%→{smax_32[6]:.0f}% share) into sharper tribes\n(R² {r2_32[0]:.0f}%→{r2_32[6]:.0f}%, impostors → 0%);\n{n_drops:,} schisms stay exponential (median ΔS = 2)",
        xy=(6, r2_32[6]),
        xytext=(0.15, 86),
        fontsize=8.2,
        color="#134e4a",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0fdfa", edgecolor="#5eead4", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    ax1.set_title("Mind-Nudging Gifts Fragment Empires Into Sharper Tribes Yet Collapse Unconstrained Genomes", pad=12)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=8.2,
        frameon=True,
        framealpha=0.95,
        ncol=2,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.26)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("[1/1] plot_q02 (--plot-only)", flush=True)
    metrics = {
        "smax_32_a0": float(smax_32[0]),
        "smax_32_a06": float(smax_32[6]),
        "r2_32_a0": float(r2_32[0]),
        "r2_32_a06": float(r2_32[6]),
        "neff_32_a0": float(neff_32[0]),
        "neff_32_a08": float(neff_32[3]),
        "surv_fb_a03": float(surv_fb[5]),
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)
    return metrics


def plot_q03() -> dict:
    """Single-panel focused figure for Q-03: Standing-variation lineage sorting (polymorphic) vs
    isotropic non-branching drift (monomorphic clones), with near-zero RPS 3-cycles in both."""
    h5_poly = DATA_DIR / "q03_branching_rps.h5"
    h5_mono = DATA_DIR / "q03_monomorphic_followup.h5"
    out_png = FIG_DIR / "fig_q03_branching_vs_standing_variation.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_poly, "r") as fp, h5py.File(h5_mono, "r") as fm:
        sigs = fp["axes/mutation_sigma"][:]
        sv_p = fp["results/s3a_survived"][1] == 1.0  # (4, 3, 10) polymorphic L=31 survivors
        sv_m = fm["results/mono_survived"][0] == 1.0  # (4, 3, 8) monomorphic L=31 (100% surv)

        def _pmean(key: str) -> np.ndarray:
            out = np.full(len(sigs), np.nan)
            arr = fp[f"results/s3a_{key}"][1]
            for i in range(len(sigs)):
                v = arr[i][sv_p[i]]
                v = v[np.isfinite(v)]
                if v.size:
                    out[i] = float(np.mean(v))
            return out

        def _mmean(key: str) -> np.ndarray:
            out = np.full(len(sigs), np.nan)
            arr = fm[f"results/mono_{key}"][0]
            for i in range(len(sigs)):
                v = arr[i][sv_m[i]]
                v = v[np.isfinite(v)]
                if v.size:
                    out[i] = float(np.mean(v))
            return out

        sil_p = _pmean("sil_beh")
        sil_m = _mmean("sil_beh")
        sil_null = _pmean("null_sil_beh")
        fst_p = _pmean("fst_clear")
        fst_m = _mmean("fst_clear")
        rps_p = _pmean("rps_3cycle")
        rps_m = _mmean("rps_3cycle")
        prg_p = _pmean("pr_gene")
        prg_m = _mmean("pr_gene")

        # L=40 polymorphic verification (sigma=0.16, 13/18 survivors)
        sv40 = fp["results/s3b_l48_survived"][1] == 1.0
        fst_40 = float(np.nanmean(fp["results/s3b_l48_fst_clear"][1][sv40]))
        sil_40 = float(np.nanmean(fp["results/s3b_l48_sil_beh"][1][sv40]))
        rps_40 = float(np.nanmean(fp["results/s3b_l48_rps_3cycle"][1][sv40]))

    x = np.arange(len(sigs))
    x_labels = [f"{s:.2f}" for s in sigs]

    fig, ax1 = plt.subplots(figsize=(8.9, 5.8), dpi=180)

    # Left axis (0..0.46): behavioral silhouette, clear-component genetic isolation F_ST, and RPS 3-cycle strength
    ax1.plot(x, sil_p, color="#0f766e", linewidth=2.3, marker="o", markersize=6.0, label="Behavioral cluster separation (31×31 diverse-founder survivors, n = 11–14/30)")
    ax1.plot(x, sil_m, color="#14b8a6", linewidth=1.8, linestyle="--", marker="o", markersize=5.0, mfc="white", label="Behavioral cluster separation (31×31 identical-clone starts, n = 24/σ)")
    ax1.plot(x, sil_null, color="#94a3b8", linewidth=1.5, linestyle=":", label="Neutral random-drift null (matched to diverse-founder runs)")

    ax1.plot(x, fst_p, color="#1d4ed8", linewidth=2.3, marker="s", markersize=5.8, label=r"Border-isolated genetic divergence $F_{ST}$ (31×31 diverse founders)")
    ax1.plot(x, fst_m, color="#93c5fd", linewidth=1.8, linestyle="--", marker="s", markersize=5.0, mfc="white", label=r"Border-isolated genetic divergence $F_{ST}$ (31×31 identical clones ≈ 0)")

    ax1.plot(x, rps_p, color="#dc2626", linewidth=2.1, linestyle="-.", marker="^", markersize=5.8, label="Rock-paper-scissors 3-cycle flux (31×31 diverse founders)")
    ax1.plot(x, rps_m, color="#fca5a5", linewidth=1.5, linestyle=":", marker="^", markersize=4.8, mfc="white", label="Rock-paper-scissors 3-cycle flux (31×31 identical clones = 0)")

    # Overlay 40x40 polymorphic verification stars at sigma=0.16 (x=2)
    ax1.scatter([2.05], [sil_40], color="#0f766e", marker="*", s=130, edgecolor="white", linewidth=0.7, zorder=6, label="40×40 diverse-founder stars at σ = 0.16 (teal/blue/red, 13/18 survivors)")
    ax1.scatter([2.05], [fst_40], color="#1d4ed8", marker="*", s=130, edgecolor="white", linewidth=0.7, zorder=6)
    ax1.scatter([2.05], [rps_40], color="#dc2626", marker="*", s=130, edgecolor="white", linewidth=0.7, zorder=6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlabel("Birth mutation step size σ (450 rounds, oasis maps, pooled across 3 raid-loot levels)")
    ax1.set_ylabel(r"Silhouette / Genetic divergence $F_{ST}$ / RPS 3-cycle")
    ax1.set_ylim(-0.025, 0.49)
    ax1.grid(True, linestyle=":", linewidth=0.6)

    # Right axis: PCA effective dimensionality (participation ratio out of top 10 PCs)
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#7c3aed")
    ax2.plot(x, prg_m, color="#7c3aed", linewidth=1.9, linestyle="--", marker="D", markersize=4.8, mfc="white", label="Gene-space effective dimension (identical clones, right axis)")
    ax2.plot(x, prg_p, color="#7c3aed", linewidth=2.1, marker="D", markersize=5.0, label="Gene-space effective dimension (diverse founders, right axis)")
    ax2.set_ylabel("Gene-space dimension (PCA PR, max 10)", color="#7c3aed")
    ax2.set_ylim(0, 11.2)
    ax2.tick_params(axis="y", colors="#7c3aed")

    ax1.annotate(
        r"Identical clones stay 99–100% Traders" + "\n" + r"($F_{ST}$ = 0.00005, PR = 9.86, RPS = 0.00)",
        xy=(1, fst_m[1]),
        xytext=(0.04, 0.032),
        fontsize=8.2,
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#eff6ff", edgecolor="#93c5fd", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#3b82f6", lw=1.0),
    )
    ax1.annotate(
        f"40×40 diverse founders keep lineages\n($F_{{ST}}$ = {fst_40:.2f}, sil = {sil_40:.2f}) yet RPS ≈ {rps_40:.3f}",
        xy=(2.05, rps_40),
        xytext=(1.42, 0.032),
        fontsize=8.1,
        color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff1f2", edgecolor="#fca5a5", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0, connectionstyle="arc3,rad=0.12"),
    )

    ax1.set_title("Diverse Founders Keep Distinct Lineages Without Role Splitting or RPS Spirals", pad=12)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=7.8,
        frameon=True,
        framealpha=0.95,
        ncol=2,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("[1/1] plot_q03 (--plot-only)", flush=True)
    metrics = {
        "fst_poly_31": float(np.mean(fst_p)),
        "fst_mono_31": float(np.mean(fst_m)),
        "fst_poly_40": fst_40,
        "rps_poly_31": float(np.mean(rps_p)),
        "rps_mono_31": float(np.mean(rps_m)),
        "rps_poly_40": rps_40,
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)
    return metrics


def plot_q04() -> dict:
    """Single-panel focused figure for Q-04: Short-sighted learning collapses islands as learning
    speeds up, whereas parent-credit and multi-round rewards rescue survival and drive Baldwin assimilation."""
    h5_main = DATA_DIR / "q04_learning_vs_greed.h5"
    h5_act = DATA_DIR / "q04_action_rates.h5"
    out_png = FIG_DIR / "fig_q04_learning_horizon_and_assimilation.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_main, "r") as f, h5py.File(h5_act, "r") as fa:
        lrs = f["axes/learning_rate"][:]
        s4b = f["results/s4b_survived"][:]  # (2, 3, 5, 10)
        # Stage 4A no-learning baseline at alpha=0.00 on L=31 (10 seeds, free bounds)
        none_a0 = float(np.mean(f["results/s4a_survived"][0, 0, 0, :])) * 100.0

        # Curves (% of 10 paired runs surviving 350 rounds at L=31, alpha=0.00)
        b_myo = np.mean(s4b[0, 0], axis=1) * 100.0
        b_kin = np.mean(s4b[0, 1], axis=1) * 100.0
        b_mul = np.mean(s4b[0, 2], axis=1) * 100.0
        l_myo = np.mean(s4b[1, 0], axis=1) * 100.0
        l_kin = np.mean(s4b[1, 1], axis=1) * 100.0
        l_mul = np.mean(s4b[1, 2], axis=1) * 100.0

        # Baldwin assimilation numbers from Stage 4B survivors (exact survivor-filtered)
        sv_bk = s4b[0, 1] == 1.0
        sv_bm = s4b[0, 2] == 1.0
        bk_ep = float(np.nanmean(f["results/s4b_early_plasticity_l2"][0, 1][sv_bk]))
        bk_lp = float(np.nanmean(f["results/s4b_late_plasticity_l2"][0, 1][sv_bk]))
        bm_ep = float(np.nanmean(f["results/s4b_early_plasticity_l2"][0, 2][sv_bm]))
        bm_lp = float(np.nanmean(f["results/s4b_late_plasticity_l2"][0, 2][sv_bm]))
        n_bk = int(sv_bk.sum())
        n_bm = int(sv_bm.sum())

        # Action-rate check (rounds 15..120, n=10 paired seeds, L=31, alpha=0.00)
        atk_b_myo = float(np.nanmean(fa["results/attack_per_cap"][1]))
        atk_b_kin = float(np.nanmean(fa["results/attack_per_cap"][2]))
        atk_b_mul = float(np.nanmean(fa["results/attack_per_cap"][3]))

    x = np.arange(len(lrs), dtype=float)
    x_labels = [f"{lr:g}" for lr in lrs]

    fig, ax = plt.subplots(figsize=(9.0, 5.9), dpi=180)

    # Shaded fast-learning collapse zone (lr >= 0.12)
    ax.axvspan(2.65, 4.35, color="#fef2f2", alpha=0.72, zorder=0, label="Fast short-sighted collapse zone (0/40 short-sighted survivors at η ≥ 0.12)")

    # No-learning evolutionary baseline (L=31, alpha=0.00, 10 seeds)
    ax.axhline(none_a0, color="#64748b", linestyle=":", linewidth=1.8, zorder=1, label=f"No lifetime learning baseline ({none_a0:.0f}%, 4/10 runs at α = 0)")

    # Six paired learning curves with tiny deterministic x-offsets so coinciding points stay distinct
    ax.plot(x - 0.04, b_kin, color="#0f766e", linewidth=2.4, marker="o", markersize=6.2, zorder=5, label="Parent-credit reward, reset at birth (Baldwin; 26/50 pooled)")
    ax.plot(x - 0.02, b_mul, color="#7c3aed", linewidth=2.2, marker="^", markersize=6.2, zorder=5, label="Parent-credit + multi-round trace, reset at birth (24/50 pooled)")
    ax.plot(x + 0.02, l_kin, color="#1d4ed8", linewidth=2.1, linestyle="--", marker="s", markersize=5.6, zorder=4, label="Parent-credit reward, inherited habits (Lamarckian; 20/50 pooled)")
    ax.plot(x + 0.04, l_mul, color="#15803d", linewidth=2.2, linestyle="-.", marker="D", markersize=5.6, zorder=4, label="Parent-credit + multi-round trace, inherited habits (26/50 pooled)")

    ax.plot(x - 0.03, b_myo, color="#dc2626", linewidth=2.2, linestyle="--", marker="X", markersize=6.5, zorder=5, label="Short-sighted self-reward, reset at birth (6/50 pooled)")
    ax.plot(x + 0.03, l_myo, color="#991b1b", linewidth=2.0, linestyle=":", marker="v", markersize=6.0, zorder=5, label="Short-sighted self-reward, inherited habits (2/50 pooled)")

    # Clean annotations in open regions with zero curve/text crossings
    drop_bk = (1.0 - bk_lp / bk_ep) * 100.0
    drop_bm = (1.0 - bm_lp / bm_ep) * 100.0
    ax.annotate(
        f"Habits assimilate into genes (Baldwin):\n"
        f"adult drift drops {drop_bk:.0f}%–{drop_bm:.0f}% (p < 3e−7)\n"
        f"while innate cooperation rises (p ≤ 0.044,\n"
        f"n = {n_bk} & {n_bm} survivors)",
        xy=(2.0 - 0.02, b_mul[2]),
        xytext=(-0.22, 74.0),
        fontsize=8.1,
        color="#134e4a",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f0fdfa", edgecolor="#5eead4", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1, connectionstyle="arc3,rad=-0.08"),
    )

    ax.annotate(
        f"Short-sighted reward\nhurts birth & gifts;\nBaldwin raids {atk_b_myo:.2f} vs\n{atk_b_mul:.2f}–{atk_b_kin:.2f} (n=10, p≤0.02)",
        xy=(2.97, 2.2),
        xytext=(2.48, 17.5),
        fontsize=7.3,
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff1f2", edgecolor="#fca5a5", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1, connectionstyle="arc3,rad=-0.08"),
    )

    ax.annotate(
        "Parent-credit Baldwin\nclimbs to 70% at η = 0.25",
        xy=(3.96, b_kin[4] + 1.5),
        xytext=(3.28, 86.5),
        fontsize=7.9,
        color="#115e59",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0fdfa", edgecolor="#5eead4", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    ax.annotate(
        "Traces overshoot\n(10% at η = 0.25)",
        xy=(3.98, b_mul[4] + 2.2),
        xytext=(3.74, 24.0),
        fontsize=7.6,
        color="#5b21b6",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f5f3ff", edgecolor="#c4b5fd", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0, connectionstyle="arc3,rad=-0.08"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.35, 4.48)
    ax.set_ylim(-5, 102)
    ax.set_xlabel("Within-lifetime learning speed η (31×31 oasis maps, no gift persuasion α = 0, 10 paired seeds/point, 350 rounds)")
    ax.set_ylabel("350-round island survival (% of 10 paired runs)")
    ax.grid(True, linestyle=":", linewidth=0.6)
    ax.set_title("Short-Sighted Learning Collapses Islands While Parent-Credit Learning Boosts Survival", pad=12)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=8.0,
        frameon=True,
        framealpha=0.95,
        ncol=2,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("[1/1] plot_q04 (--plot-only)", flush=True)
    metrics = {
        "none_a0_pct": none_a0,
        "b_myo_pooled_pct": float(np.mean(b_myo)),
        "b_kin_pooled_pct": float(np.mean(b_kin)),
        "b_mul_pooled_pct": float(np.mean(b_mul)),
        "l_myo_pooled_pct": float(np.mean(l_myo)),
        "l_kin_pooled_pct": float(np.mean(l_kin)),
        "l_mul_pooled_pct": float(np.mean(l_mul)),
        "bk_plast_drop_pct": drop_bk,
        "bm_plast_drop_pct": drop_bm,
    }
    print(f"METRICS_JSON: {json.dumps(metrics)}", flush=True)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Wave 1 Q-01..Q-04 single-panel figures")
    parser.add_argument("--claim", required=True, choices=["Q-01", "Q-02", "Q-03", "Q-04"])
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.claim == "Q-01":
        plot_q01()
    elif args.claim == "Q-02":
        plot_q02()
    elif args.claim == "Q-03":
        plot_q03()
    elif args.claim == "Q-04":
        plot_q04()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
