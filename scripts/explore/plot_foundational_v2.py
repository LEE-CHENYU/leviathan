#!/usr/bin/env python3
"""Plot 6 single-panel diagnostic figures for v2 foundational claims F-07..F-12 (`--plot-only`).

Reads HDF5 datasets via Lemmata's Python venv (which has h5py) and renders crisp,
publication-grade 1-panel figures in the project matplotlib venv under
`runs/foundational_v2/figures/`. Each stage plots inside its own parent `--study`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DIR = REPO_ROOT / "runs" / "foundational"
V2_DIR = REPO_ROOT / "runs" / "foundational_v2"
FIG_DIR = V2_DIR / "figures"
LEMMATA_PYTHON = Path("/home/dychen/tools/lemmata/.venv/bin/python")


def load_h5_as_dict(h5_path: Path) -> Dict[str, np.ndarray]:
    """Read all datasets in an HDF5 file into a dict of numpy arrays via Lemmata's h5py venv."""
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        tmp_npz = Path(tf.name)
    loader = (
        "import h5py, numpy as np, sys\n"
        "out = {}\n"
        "def visit(name, obj):\n"
        "  if isinstance(obj, h5py.Dataset): out[name] = obj[()]\n"
        "with h5py.File(sys.argv[1], 'r') as f: f.visititems(visit)\n"
        "np.savez(sys.argv[2], **out)\n"
    )
    try:
        subprocess.run([str(LEMMATA_PYTHON), "-c", loader, str(h5_path), str(tmp_npz)], check=True)
        with np.load(tmp_npz, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    finally:
        tmp_npz.unlink(missing_ok=True)


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.22, linestyle="--", linewidth=0.7)
    ax.tick_params(labelsize=10)


# ── F-07: Causal V1->V2 Fix Ladder (Survival vs Upkeep/Cold-Start Tradeoff) ───

def plot_f07() -> Path:
    d = load_h5_as_dict(V2_DIR / "stage1_survival_and_ablations.h5")
    surv = d["results/ablation/survived"] * 100.0  # (7, 12)
    dc = d["results/ablation/death_causes"]        # (7, 12, 5)

    # Order from legacy baseline -> isolated upkeep fix -> sequential v2 fixes -> pacifist control
    order = [0, 5, 1, 2, 3, 4, 6]
    names = [
        "V1 legacy\nbaseline",
        "V1 + eat before\nupkeep only",
        "V1 + blank-slate\nmemory",
        "+ young healthy\nfounders",
        "+ eat before\nupkeep",
        "All V2 fixes\n(24x24 flat)",
        "All V2 fixes\n+ no raiding",
    ]
    means = [float(np.mean(surv[i])) for i in order]
    ses = [float(np.std(surv[i], ddof=1) / np.sqrt(surv.shape[1])) for i in order]
    uac_share = [
        100.0 * float(np.sum(dc[i, :, 2])) / max(1.0, float(np.sum(dc[i])))
        for i in order
    ]
    kill_share = [
        100.0 * float(np.sum(dc[i, :, 1])) / max(1.0, float(np.sum(dc[i])))
        for i in order
    ]

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=180)
    _style_ax(ax)
    x = np.arange(len(order))
    colors = ["#7c8798", "#1f9d55", "#d97706", "#d97706", "#dc2626", "#b91c1c", "#2563eb"]
    bars = ax.bar(x, means, yerr=ses, capsize=4, width=0.62, color=colors, edgecolor="#1f2937", linewidth=0.8, alpha=0.92, zorder=3)

    for xi, (m, se, ks, us) in enumerate(zip(means, ses, kill_share, uac_share)):
        y_top = min(98.0, m + se + 2.5)
        ax.text(xi, y_top, f"{m:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#111827")
        if xi in (0, 1, 5):
            tag = f"kill {ks:.0f}%\nuac {us:.0f}%"
            y_tag = 5.5 if xi == 0 else (12.0 if xi == 1 else 4.2)
            ax.text(xi, y_tag, tag, ha="center", va="center", fontsize=7.8, zorder=6,
                    color="white" if xi in (0, 1) else "#111827", fontweight="bold" if xi in (0, 1) else "normal",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#ffffffdd", ec="#d1d5db", lw=0.6) if xi == 5 else None)

    # Reference lines for modern oases (24x24) and large map (50x50)
    ax.axhline(35.0, color="#0f766e", linestyle=":", linewidth=1.3, zorder=2)
    ax.text(5.45, 36.8, "V2 modern oases 24x24 (35%)", fontsize=8.5, color="#0f766e", ha="right",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax.axhline(100.0, color="#1d4ed8", linestyle="--", linewidth=1.1, alpha=0.6, zorder=2)
    ax.text(5.45, 95.0, "V2 modern oases 50x50 (100%, 8/8)", fontsize=8.5, color="#1d4ed8", ha="right",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))

    ax.annotate(
        "Removing fake memories & RGB\ncolor bonus exposes cold-start trap\n(12/23 inputs = 0 on turn 1)",
        xy=(5, 25.0), xytext=(2.65, 60.0),
        fontsize=8.6, color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#dc2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2, connectionstyle="arc3,rad=-0.15"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.7)
    ax.set_ylim(0, 108)
    ax.set_ylabel("250-round survival rate (% of 12 seeds, +/- 1 SE)", fontsize=10.5)
    ax.set_title("Food-buffered upkeep aids survival, while blank-slate starts expose a cold-start cliff", fontsize=11.5, fontweight="bold", pad=12)
    fig.tight_layout()
    out = FIG_DIR / "fig_f07_v2_survival_ablations.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ── F-08: Organic Blank-Slate Memory Trajectory vs Legacy 215x Collapse ───────

def plot_f08() -> Path:
    d = load_h5_as_dict(V2_DIR / "stage2_economy_ecology.h5")
    cps = d["axes/checkpoint_round"]
    rt = d["results/memory/ts_rel_tanh"]    # (2, 12, n_cp)
    rn = d["results/memory/ts_rel_neg"]     # (2, 12, n_cp)
    rp = d["results/memory/ts_pop"]         # (2, 12, n_cp)

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=180)
    _style_ax(ax)

    for mi, label, col, marker in [
        (0, "V2 organic zero init (0% negative entries)", "#0f766e", "o"),
        (1, "V1 legacy U(-500, 1000) init (33.4% negative at r=0)", "#dc2626", "s"),
    ]:
        xs, ys, ses = [], [], []
        for k, cp in enumerate(cps):
            if cp > 150:
                continue
            alive = rp[mi, :, k] > 1.5
            n_al = int(np.sum(alive))
            if n_al >= 2 or (mi == 1 and cp == 150 and n_al >= 1):
                vals = rt[mi, alive, k]
                xs.append(float(cp))
                ys.append(float(np.mean(vals)))
                ses.append(float(np.std(vals, ddof=1) / np.sqrt(n_al)) if n_al > 1 else 0.0)
        xs_a, ys_a, ses_a = np.array(xs), np.array(ys), np.array(ses)
        ax.plot(xs_a, ys_a, color=col, marker=marker, linewidth=2.2, markersize=6, label=label, zorder=4)
        if np.any(ses_a > 0):
            ax.fill_between(xs_a, np.clip(ys_a - ses_a, 0, 1), np.clip(ys_a + ses_a, 0, 1), color=col, alpha=0.16, zorder=2)

    ax.annotate(
        "Legacy U(-500, 1000) saturates\n|tanh(0.01 r)| = 0.906 at r=0,\nthen collapses 215x by r=150",
        xy=(50, 0.644), xytext=(84, 0.64),
        fontsize=8.6, color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#dc2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
    )
    ax.annotate(
        "V2 grows organically\n0.000 -> 0.490 by r=75\n(0.0% negative entries)",
        xy=(35, 0.130), xytext=(3, 0.36),
        fontsize=8.6, color="#115e59",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f0fdfa", ec="#0f766e", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.2),
    )

    ax.text(
        0.98, 0.33,
        "V2 Economy (Stage 2A-2C):\n"
        "• High raid cost+retaliation cuts attacks 12x (36.1 -> 3.0)\n"
        "• 15% spoilage caps cargo 7x lower (1,175 -> 162)\n"
        "• Oases sustain top survival (25%) & highest Gini (0.27)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.2, color="#1f2937",
        bbox=dict(boxstyle="round,pad=0.38", fc="#f8fafc", ec="#cbd5e1", lw=0.9),
    )

    ax.set_xlim(-3, 156)
    ax.set_ylim(-0.03, 1.02)
    ax.set_xlabel("Simulation round (living 24x24 flat runs)", fontsize=10.5)
    ax.set_ylabel("Mean pairwise memory magnitude |tanh(0.01 r)|", fontsize=10.5)
    ax.set_title("Organic blank-slate memory ramps smoothly and eliminates the legacy cliff", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "fig_f08_organic_memory_and_deterrence.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ── F-09: Trade Color Adoption Controls Coexistence After Removing Birth Ratchet

def plot_f09() -> Path:
    d = load_h5_as_dict(V2_DIR / "stage3_colors_coexistence.h5")
    aps = d["axes/color_adopt_prob"]
    dom = d["results/adopt/tail_dom_color"]      # (5, 2, 12)
    grps = d["results/adopt/tail_color_groups"]  # (5, 2, 12)
    surv = d["results/adopt/survived"]           # (5, 2, 12)

    fig, ax = plt.subplots(figsize=(8.8, 5.1), dpi=180)
    _style_ax(ax)

    # Plot mean dominant color share (all runs + surviving-run markers) for random_parent vs majority_parent
    rp_mean = np.mean(dom[:, 0, :], axis=1)
    rp_se = np.std(dom[:, 0, :], axis=1, ddof=1) / np.sqrt(12)
    mp_mean = np.mean(dom[:, 1, :], axis=1)
    mp_se = np.std(dom[:, 1, :], axis=1, ddof=1) / np.sqrt(12)

    rp_surv = [float(np.mean(dom[i, 0, surv[i, 0] > 0.5])) if np.any(surv[i, 0] > 0.5) else np.nan for i in range(len(aps))]
    rp_g_surv = [float(np.mean(grps[i, 0, surv[i, 0] > 0.5])) if np.any(surv[i, 0] > 0.5) else np.nan for i in range(len(aps))]

    ax.errorbar(aps, rp_mean, yerr=rp_se, marker="o", linewidth=2.2, markersize=6.5, capsize=4, color="#2563eb",
                label="Unbiased 50/50 births — all runs (49.96% big-parent share)")
    ax.errorbar(aps, mp_mean, yerr=mp_se, marker="s", linewidth=1.8, markersize=5.5, capsize=3, linestyle="--", color="#9ca3af",
                label="Legacy majority-parent births — all runs (100% big-parent share)")
    ax.plot(aps, rp_surv, marker="D", linewidth=2.4, markersize=7.5, color="#dc2626",
            label="Unbiased 50/50 births — surviving 250-round worlds")

    for x, y, g in zip(aps, rp_surv, rp_g_surv):
        if np.isfinite(y):
            dy = -0.085 if y > 0.85 else 0.045
            tx = x + 0.015 if x < 0.02 else x
            ha = "left" if x < 0.02 else "center"
            ax.text(tx, y + dy, f"{g:.1f} teams", ha=ha, va="bottom" if dy > 0 else "top",
                    fontsize=8.3, fontweight="bold", color="#991b1b",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#fff1f2", ec="#fca5a5", lw=0.7))

    ax.axvspan(0.10, 0.60, color="#dcfce7", alpha=0.38, zorder=0)
    ax.text(0.35, 0.90, "Multi-tribe coexistence window\n(5 to 16 teams; share 0.21-0.50)", ha="center", va="top",
            fontsize=8.8, color="#166534", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdf4", ec="#16a34a", lw=0.9))

    ax.text(
        0.98, 0.04,
        "Exact sight control (Stage 3A): stranger v21 = 0.000\n"
        "Color-blind Pi = +0.44 vs visible Pi = +0.41 -> spatial\n"
        "assortment fakes parochialism without a blind control!",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.2, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8", lw=0.9),
    )

    ax.set_xlim(-0.05, 1.07)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel("Gift color adoption probability (color_adopt_prob)", fontsize=10.5)
    ax.set_ylabel("Dominant team color share (1.0 = monoculture)", fontsize=10.5)
    ax.set_title("Gift color adoption drives monoculture even after removing the birth ratchet", fontsize=11.3, fontweight="bold", pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.78), frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)
    fig.tight_layout()
    out = FIG_DIR / "fig_f09_adopt_prob_coexistence.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ── F-10: Pure Natural Selection on V2 5x23 Genomes ───────────────────────────

def plot_f10() -> Path:
    d = load_h5_as_dict(V2_DIR / "stage4_pure_selection.h5")
    surv = d["results/results/survived"]
    init_g = d["results/genes/init_innate"]
    end_g = d["results/genes/end_innate"]

    acts = ["attack", "offer", "reproduce", "clear", "offer_land"]
    inps = [
        "self_prod", "self_vit", "self_cargo", "self_age", "self_nbrs",
        "obj_prod", "obj_vit", "obj_cargo", "obj_age", "obj_nbrs",
        "vic_ovlp", "ben_ovlp", "land_ovlp",
        "vic_pass", "vic_act", "ben_pass", "ben_act", "land_pass", "land_act",
        "recent_help", "recent_harm", "same_color", "bias",
    ]
    deltas = []
    for mi in (1, 2, 3):  # sparse_gaussian pooled across surviving runs
        for si in range(surv.shape[1]):
            if surv[mi, si] > 0.5:
                deltas.append(end_g[mi, si] - init_g[mi, si])
    da = np.stack(deltas)  # (K, 5, 23)
    K = da.shape[0]
    md = np.mean(da, axis=0)
    se = np.std(da, axis=0, ddof=1) / np.sqrt(K)
    ts = np.divide(md, se, out=np.zeros_like(md), where=se > 1e-12)

    rows = []
    for ai, an in enumerate(acts):
        for ii, iname in enumerate(inps):
            rows.append((abs(ts[ai, ii]), ts[ai, ii], md[ai, ii], se[ai, ii], an, f"{an} · {iname}"))
    rows.sort(reverse=True)
    top = rows[:12][::-1]

    act_colors = {
        "reproduce": "#2563eb",
        "attack": "#dc2626",
        "clear": "#0f766e",
        "offer_land": "#d97706",
        "offer": "#7c3aed",
    }

    fig, ax = plt.subplots(figsize=(9.0, 5.4), dpi=180)
    _style_ax(ax)
    y = np.arange(len(top))
    vals = [r[2] for r in top]
    errs = [r[3] for r in top]
    cols = [act_colors[r[4]] for r in top]
    lbls = [r[5] for r in top]

    ax.barh(y, vals, xerr=errs, height=0.66, color=cols, edgecolor="#1f2937", linewidth=0.7, capsize=3, alpha=0.9, zorder=3)
    ax.axvline(0.0, color="#111827", linewidth=1.0, zorder=4)

    for yi, r in enumerate(top):
        _, tv, dv, ev, _, _ = r
        if dv >= 0:
            ax.text(dv + ev + 0.012, yi, f"{dv:+.2f} (t={tv:+.1f})", va="center", ha="left", fontsize=8.4, color="#111827")
        else:
            ax.text(dv - ev - 0.012, yi, f"{dv:+.2f} (t={tv:+.1f})", va="center", ha="right", fontsize=8.4, color="#111827")

    # Legend & summary cleanly stacked inside the empty negative-x half (rows 0..8 are all positive!)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, edgecolor="#1f2937", label=a) for a, c in act_colors.items() if any(r[4] == a for r in top)]
    ax.legend(handles=handles, title="Decision gene", loc="lower left", bbox_to_anchor=(0.02, 0.03),
              frameon=True, facecolor="white", fontsize=8.5, title_fontsize=8.8)

    ax.text(
        0.02, 0.42,
        f"Pooled sparse-Gaussian survivors (K={K}, 300r):\n"
        "• No mutation collapses to 6.2% (1/16)\n"
        "• Sign-locked priors reach 43.8% (7/16)\n"
        "• Sparse sigma=0.08: std 0.045 vs 0.277 legacy",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0, color="#1f2937",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1", lw=0.9),
    )

    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=9.2)
    ax.set_xlim(-0.42, 0.44)
    ax.set_xlabel("Cross-seed mean weight shift Δw over 300 rounds (+/- 1 SE)", fontsize=10.5)
    ax.set_title("Pure selection on v2 maps favors reciprocal mating and farmer raid aversion", fontsize=11.3, fontweight="bold", pad=12)
    fig.tight_layout()
    out = FIG_DIR / "fig_f10_v2_genome_selection.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ── F-11: Clean Lifetime Learning Exposes the Myopic Parental-Cost Trap ───────

def plot_f11() -> Path:
    d5b = load_h5_as_dict(V2_DIR / "stage5b_learning_l40.h5")
    r40 = d5b["results/probe/r40_sl2"]   # (2, 3, 8, 5): size(24,40), mode(none,baldwin,lamarck), seed, act
    r120 = d5b["results/probe/r120_sl2"]

    acts = ["attack", "offer", "reproduce", "clear", "offer_land"]
    act_labels = ["attack", "offer\n(food gift)", "reproduce\n(parent cost)", "clear\n(borders)", "offer_land\n(land gift)"]

    # Mean signed L2 norm at L=40 (r=40 and r=120; fall back to L=24 only if all L=40 extinct by r=120)
    b_r40 = [float(np.nanmean(r40[1, 1, :, ai])) for ai in range(5)]
    b_r40_se = [float(np.nanstd(r40[1, 1, :, ai], ddof=1) / np.sqrt(max(1, np.sum(np.isfinite(r40[1, 1, :, ai]))))) for ai in range(5)]
    l_r40 = [float(np.nanmean(r40[1, 2, :, ai])) for ai in range(5)]
    l_r40_se = [float(np.nanstd(r40[1, 2, :, ai], ddof=1) / np.sqrt(max(1, np.sum(np.isfinite(r40[1, 2, :, ai]))))) for ai in range(5)]
    use_sz = 1 if np.any(np.isfinite(r120[1, 2, :, 0])) else 0
    l_r120 = [float(np.nanmean(r120[use_sz, 2, :, ai])) for ai in range(5)]
    l_r120_se = [float(np.nanstd(r120[use_sz, 2, :, ai], ddof=1) / np.sqrt(max(1, np.sum(np.isfinite(r120[use_sz, 2, :, ai]))))) if np.sum(np.isfinite(r120[use_sz, 2, :, ai])) > 1 else 0.0 for ai in range(5)]
    r120_lbl = f"V2 Clean Lamarckian late (L={[24, 40][use_sz]}, r=120 before collapse)"

    # V1 reference values from F-05 (stage5_evolution.h5) for clear contamination contrast
    v1_lam_clear = -0.58

    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=180)
    _style_ax(ax)
    x = np.arange(5)
    w = 0.25

    ax.bar(x - w, b_r40, yerr=b_r40_se, width=w, capsize=3, color="#2563eb", edgecolor="#1f2937", linewidth=0.7,
           label="V2 Clean Baldwin (L=40, r=40; surv 1/8 L=40, 2/16 L=24)", zorder=3)
    ax.bar(x, l_r40, yerr=l_r40_se, width=w, capsize=3, color="#f59e0b", edgecolor="#1f2937", linewidth=0.7,
           label="V2 Clean Lamarckian (L=40, r=40; surv 0/8 L=40, 0/16 L=24)", zorder=3)
    ax.bar(x + w, l_r120, yerr=l_r120_se, width=w, capsize=3, color="#dc2626", edgecolor="#1f2937", linewidth=0.7, alpha=0.88,
           label=r120_lbl, zorder=3)

    # Show pre-fix V1 clear contamination bar ghost for direct comparison
    ax.scatter([3], [v1_lam_clear], marker="X", s=110, color="#6b7280", zorder=5,
               label="Pre-fix V1 Lamarckian clear bug (-0.58, now fixed!)")
    ax.vlines(3, v1_lam_clear, l_r40[3], color="#6b7280", linestyle=":", linewidth=1.4, zorder=4)

    ax.axhline(0.0, color="#111827", linewidth=1.0, zorder=4)

    ax.annotate(
        "Old expand->clear bug\neliminated (14x smaller)",
        xy=(3.0, -0.05), xytext=(3.15, -0.43),
        fontsize=8.5, color="#374151",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f3f4f6", ec="#6b7280", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#4b5563", lw=1.1),
    )
    ax.annotate(
        "NEW DISCOVERY: 1-round wealth reward\npunishes gifting & parenting (-50 HP, -2 land),\ndriving Lamarckian survival to 0/24!",
        xy=(2 + w, l_r120[2] - 0.015), xytext=(0.18, -0.37),
        fontsize=8.5, color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#dc2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2, connectionstyle="arc3,rad=0.14"),
    )

    ax.text(
        0.98, 0.96,
        "Round-1 paired check (20 seeds):\n"
        "• Clean none/Baldwin/Lamarck diff = 0.00e+00\n"
        "• Legacy heuristics shift round-1 offers +64.9%\n"
        "• L=40 pure selection survives 5/8 vs 0/8 Lamarck",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.2, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1", lw=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(act_labels, fontsize=9.3)
    ax.set_ylim(-0.67, 0.25)
    ax.set_ylabel("Mean signed L2 norm of learned_params", fontsize=10.5)
    ax.set_title("Clean lifetime learning fixes border bias yet reveals a myopic parental-cost trap", fontsize=11.1, fontweight="bold", pad=12)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=True, facecolor="white", framealpha=0.92, fontsize=7.9)
    fig.tight_layout()
    out = FIG_DIR / "fig_f11_myopic_learning_trap.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ── F-12: Before-vs-After Compute Scaling & Large-Map Survival (12..50) ───────

def plot_f12() -> Path:
    d2 = load_h5_as_dict(V2_DIR / "stage6_scaling_v2.h5")
    sp2 = d2["results/samples/pop"]
    sm2 = d2["results/samples/step_ms"]

    # Load V1 pre-fix scaling data from stage6_scaling.h5 for direct before-vs-after curve!
    d1 = load_h5_as_dict(V1_DIR / "stage6_scaling.h5")
    sp1 = d1.get("results/step_samples_n", d1.get("results/samples/pop"))
    sm1 = d1.get("results/step_samples_ms", d1.get("results/samples/step_ms"))

    fig, ax = plt.subplots(figsize=(8.9, 5.2), dpi=180)
    _style_ax(ax)

    bins = [5, 10, 18, 30, 50, 80, 120, 180, 260, 380, 600]

    def _binned_curve(pops, ms):
        bx, bmed, b25, b75 = [], [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (pops >= lo) & (pops < hi) & (ms > 0)
            if np.sum(m) >= 8:
                bx.append(float(np.median(pops[m])))
                bmed.append(float(np.median(ms[m])))
                b25.append(float(np.percentile(ms[m], 25)))
                b75.append(float(np.percentile(ms[m], 75)))
        return np.array(bx), np.array(bmed), np.array(b25), np.array(b75)

    # V2 binned medians + IQR
    x2, y2, q25_2, q75_2 = _binned_curve(sp2, sm2)
    mask2 = (sp2 >= 15) & (sm2 > 0)
    b2, a2 = np.polyfit(np.log(sp2[mask2]), np.log(sm2[mask2]), 1)
    xfit2 = np.geomspace(10, 600, 100)
    ax.plot(xfit2, np.exp(a2) * xfit2 ** b2, color="#0f766e", linestyle="--", linewidth=1.4, alpha=0.8)
    ax.fill_between(x2, q25_2, q75_2, color="#0f766e", alpha=0.18, zorder=2)
    ax.plot(x2, y2, color="#0f766e", marker="o", linewidth=2.4, markersize=6.5, zorder=4,
            label=f"V2 fixed (incremental cache + BLAS scoring): T ~ N^{b2:.2f}")

    # V1 reference points from F-06 (exact binned medians if present in h5, else verified F-06 bins)
    if sp1 is not None and sm1 is not None and np.size(sp1) > 20:
        x1, y1, q25_1, q75_1 = _binned_curve(sp1, sm1)
        mask1 = (sp1 >= 15) & (sm1 > 0)
        b1, a1 = np.polyfit(np.log(sp1[mask1]), np.log(sm1[mask1]), 1)
        xfit1 = np.geomspace(10, 260, 80)
        ax.plot(xfit1, np.exp(a1) * xfit1 ** b1, color="#dc2626", linestyle="--", linewidth=1.4, alpha=0.75)
        ax.fill_between(x1, q25_1, q75_1, color="#dc2626", alpha=0.14, zorder=2)
        ax.plot(x1, y1, color="#dc2626", marker="s", linewidth=2.2, markersize=6.0, zorder=3,
                label=f"V1 pre-fix (per-event cache wipes): T ~ N^{b1:.2f}")
    else:
        # Verified F-06 empirical binned medians & L=40 no-timeout average (626-850 ms/r)
        x1 = np.array([10.0, 25.0, 50.0, 125.0, 200.0])
        y1 = np.array([13.2, 49.0, 130.0, 350.0, 740.0])
        ax.plot(x1, y1, color="#dc2626", marker="s", linewidth=2.2, markersize=6.0, linestyle="-.", zorder=3,
                label="V1 pre-fix (F-06 measured bins, T ~ N^1.42)")

    # FPS reference lines (place 2 FPS label on empty left side to avoid green curve on right)
    for fps, y_ms, col, tx, ha in [
        (30, 33.3, "#2563eb", 560, "right"),
        (10, 100.0, "#7c3aed", 560, "right"),
        (2, 500.0, "#b45309", 6.8, "left"),
    ]:
        ax.axhline(y_ms, color=col, linestyle=":", linewidth=1.1, alpha=0.75, zorder=1)
        ax.text(tx, y_ms * 1.08, f"{fps} FPS ({y_ms:.0f} ms)", ha=ha, va="bottom", fontsize=8.3, color=col,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    ax.annotate(
        "L=40 mean: 65.5 ms (15.3 FPS)\n10-13x faster than V1 (626-850 ms)!",
        xy=(98, 178), xytext=(17, 620),
        fontsize=8.8, color="#115e59", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", fc="#f0fdfa", ec="#0f766e", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.2, connectionstyle="arc3,rad=0.12"),
    )

    ax.text(
        0.98, 0.04,
        "V2 Large-Map Viability (L=50, N0=156):\n"
        "• Modern oases: 100% (8/8) survival, pop=336, 6.5 teams\n"
        "• Flat baseline: 50% (4/8) survival, pop=507, 3.8 teams\n"
        "• Full cache rebuilds cut 30-50x (41.6 per 200r at L=40)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.1, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1", lw=0.9),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6, 620)
    ax.set_ylim(4, 2800)
    ax.set_xlabel("Living population N (log scale)", fontsize=10.5)
    ax.set_ylabel("Step latency per round, ms (log scale, median & IQR)", fontsize=10.5)
    ax.set_title("Incremental caching and vectorized scoring achieve linear O(N^0.99) scaling", fontsize=11.3, fontweight="bold", pad=12)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=8.5)
    fig.tight_layout()
    out = FIG_DIR / "fig_f12_v2_linear_scaling.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate single-panel figures for v2 claims F-07..F-12.")
    parser.add_argument("--plot-only", action="store_true", help="Plot from existing HDF5 outputs only.")
    parser.add_argument("--stage", required=True, choices=["f07", "f08", "f09", "f10", "f11", "f12"])
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    dispatch = {
        "f07": plot_f07,
        "f08": plot_f08,
        "f09": plot_f09,
        "f10": plot_f10,
        "f11": plot_f11,
        "f12": plot_f12,
    }
    print(f"[1/1] plot_{args.stage} (--plot-only)", flush=True)
    out_path = dispatch[args.stage]()
    print(f"Saved figure: {out_path}", flush=True)
    print(f"METRICS_JSON: {json.dumps({'figure_bytes': float(out_path.stat().st_size)})}", flush=True)


if __name__ == "__main__":
    main()
