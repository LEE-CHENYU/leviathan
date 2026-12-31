#!/usr/bin/env python3
"""Export round-450 agent behavior profiles & 3D gene PCA snapshots for Q-03.

Writes:
  - runs/wave1_q01_q04/q03_profile_snapshots.h5
  - lemmata/views/q03-behavior-4roles-3d.yaml
  - lemmata/views/q03-behavior-clustered-3d.yaml
  - lemmata/views/q03-gene-pca-clones-vs-diverse-3d.yaml

Can replay the 4 deterministic Q-03 runs from scratch (--replay) or ingest a
precomputed JSON snapshot (--from-json) produced from the exact same seeds.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
import yaml
from sklearn.decomposition import PCA

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evolutionary.config import SimulationConfig
from evolutionary.engine import Engine
from scripts.explore.run_q03_branching_rps import classify_guild, measure_branching_and_spatial
from scripts.explore.run_q03_monomorphic_followup import _make_viable_monomorphic_ancestor

ROLE_META = [
    (0, "Raider", "#ef4444"),
    (1, "Trader", "#14b8a6"),
    (2, "Hermit", "#a855f7"),
    (3, "Generalist", "#f59e0b"),
]

SPECS = [
    (
        "poly_clustered",
        "Diverse · Clustered",
        "31×31, σ=0.16, loot=0.75 (seed index 0): crisp behavioral clusters across Traders, Generalists & Raiders",
        "poly",
        31,
        2,
        1,
        0,
        0.16,
        0.75,
        450,
    ),
    (
        "poly_4roles",
        "Diverse · All 4 Roles",
        "31×31, σ=0.25, loot=1.50 (seed index 7): all four roles (Traders, Hermits, Generalists, Raiders) coexist",
        "poly",
        31,
        3,
        2,
        7,
        0.25,
        1.50,
        450,
    ),
    (
        "poly_crisp",
        "Diverse · Sharp Lineages",
        "31×31, σ=0.04, loot=0.75 (seed index 5): low-mutation surviving lineages with sharp separation",
        "poly",
        31,
        0,
        1,
        5,
        0.04,
        0.75,
        450,
    ),
    (
        "mono_clones",
        "Identical Clones",
        "31×31, σ=0.16, loot=0.75 (seed index 0): open-border clones stay one isotropic Trader cloud",
        "mono",
        31,
        2,
        1,
        0,
        0.16,
        0.75,
        450,
    ),
]


def _run_one(spec: tuple[Any, ...]) -> Dict[str, Any]:
    key, label, desc, kind, L, mi, li_l, si, sigma, loot_eff, rounds = spec
    N0 = (L // 4) ** 2
    if kind == "poly":
        ii = 1
        seed = 60000 + L * 100 + ii * 2000 + mi * 400 + li_l * 100 + si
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
            monomorphic_init=False,
            learning_mode="none",
        )
        eng = Engine(config=cfg)
        isl = eng.island
    else:
        gi = 0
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

    for _ in range(1, rounds + 1):
        if isl.current_member_num <= 2:
            break
        eng.step()

    stats = measure_branching_and_spatial(isl, rng_seed=seed + 999)
    members = isl.current_members
    G = np.vstack([m.genome_vector() for m in members])
    pca = PCA(n_components=3, random_state=42).fit_transform(G - G.mean(axis=0, keepdims=True))
    p_scale = float(np.max(np.abs(pca))) + 1e-9
    pca_norm = pca / p_scale

    agents = []
    member_guild = {}
    for i, m in enumerate(members):
        bars = m.personality_bars()
        g = int(classify_guild(bars))
        member_guild[m.id] = g
        agents.append(
            {
                "id": int(m.id),
                "g": g,
                "agg": round(float(bars["aggression"]), 3),
                "gen": round(float(bars["generosity"]), 3),
                "opn": round(float(bars["open_borders"]), 3),
                "lnd": round(float(bars["land_sharing"]), 3),
                "fam": round(float(bars["family"]), 3),
                "p1": round(float(pca_norm[i, 0]), 3),
                "p2": round(float(pca_norm[i, 1]), 3),
                "p3": round(float(pca_norm[i, 2]), 3),
                "land": int(m.land_num),
                "vit": round(float(m.vitality), 1),
            }
        )

    h, w = isl.land.shape
    grid = [
        [-1 if isl.land.owner[r, c] is None else member_guild.get(isl.land.owner[r, c].id, -1) for c in range(w)]
        for r in range(h)
    ]
    counts = [sum(1 for a in agents if a["g"] == k) for k in range(4)]
    return {
        "key": key,
        "label": label,
        "desc": desc,
        "L": L,
        "sigma": sigma,
        "loot": loot_eff,
        "round": int(isl.current_round),
        "n": len(agents),
        "counts": counts,
        "sil": round(float(stats["sil_beh"]), 3) if np.isfinite(stats["sil_beh"]) else 0.0,
        "fst": round(float(stats["fst_clear"]), 4) if np.isfinite(stats["fst_clear"]) else 0.0,
        "pr_gene": round(float(stats["pr_gene"]), 2) if np.isfinite(stats["pr_gene"]) else 0.0,
        "agents": agents,
        "grid": grid,
    }


def _write_h5(datasets: List[Dict[str, Any]], out_h5: Path) -> None:
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as fh:
        fh.attrs["study"] = "Q-03 Personality Branching And RPS Spirals"
        fh.attrs["premise"] = "A-02"
        fh.attrs["description"] = (
            "Round-450 per-agent 5D behavior profiles, normalized 3D gene PCA coordinates, "
            "role guild labels (0=Raider, 1=Trader, 2=Hermit, 3=Generalist), and 31x31 owner-role maps."
        )
        for d in datasets:
            grp = fh.create_group(d["key"])
            grp.attrs["label"] = d["label"]
            grp.attrs["description"] = d["desc"]
            grp.attrs["grid_size"] = int(d["L"])
            grp.attrs["mutation_sigma"] = float(d["sigma"])
            grp.attrs["loot_efficiency"] = float(d["loot"])
            grp.attrs["round"] = int(d["round"])
            grp.attrs["population"] = int(d["n"])
            grp.attrs["silhouette_beh"] = float(d["sil"])
            grp.attrs["fst_clear"] = float(d["fst"])
            grp.attrs["pca_pr_gene"] = float(d["pr_gene"])

            ag = d["agents"]
            grp.create_dataset("agent_id", data=np.array([a["id"] for a in ag], dtype=np.int32))
            grp.create_dataset("guild", data=np.array([a["g"] for a in ag], dtype=np.int8))
            grp.create_dataset("aggression", data=np.array([a["agg"] for a in ag], dtype=np.float32))
            grp.create_dataset("generosity", data=np.array([a["gen"] for a in ag], dtype=np.float32))
            grp.create_dataset("open_borders", data=np.array([a["opn"] for a in ag], dtype=np.float32))
            grp.create_dataset("land_sharing", data=np.array([a["lnd"] for a in ag], dtype=np.float32))
            grp.create_dataset("family", data=np.array([a["fam"] for a in ag], dtype=np.float32))
            grp.create_dataset(
                "gene_pca_3d",
                data=np.array([[a["p1"], a["p2"], a["p3"]] for a in ag], dtype=np.float32),
            )
            grp.create_dataset("land_num", data=np.array([a["land"] for a in ag], dtype=np.int32))
            grp.create_dataset("vitality", data=np.array([a["vit"] for a in ag], dtype=np.float32))
            grp.create_dataset("owner_guild_grid", data=np.array(d["grid"], dtype=np.int8))


def _behavior_series(ds: Dict[str, Any]) -> List[Dict[str, Any]]:
    series = []
    for gid, rname, color in ROLE_META:
        sub = [a for a in ds["agents"] if a["g"] == gid]
        if not sub:
            continue
        series.append(
            {
                "label": rname,
                "color": color,
                "mode": "scatter",
                "x": [a["agg"] for a in sub],
                "y": [a["gen"] for a in sub],
                "z": [a["opn"] for a in sub],
                "sizes": [round(max(3.0, min(6.2, 2.8 + math.sqrt(a["land"]) * 0.7)), 2) for a in sub],
                "labels": [f"#{a['id']} ({a['land']} tiles, vit {a['vit']})" for a in sub],
            }
        )
    return series


def _write_views(datasets: List[Dict[str, Any]], views_dir: Path) -> List[Path]:
    views_dir.mkdir(parents=True, exist_ok=True)
    by_key = {d["key"]: d for d in datasets}
    written: List[Path] = []

    # 1. All 4 roles in 3D Behavior Cube (SPEC-02)
    d4 = by_key["poly_4roles"]
    v1 = {
        "id": "q03-behavior-4roles-3d",
        "title": "3D Behavior Profiles: All Four Coexisting Roles (Round 450)",
        "description": (
            f"Diverse-founder 31×31 survivor (σ={d4['sigma']}, loot={d4['loot']}, N={d4['n']}: "
            f"{d4['counts'][0]} Raiders, {d4['counts'][1]} Traders, {d4['counts'][2]} Hermits, "
            f"{d4['counts'][3]} Generalists). Drag to orbit or switch to X–Y / X–Z projections."
        ),
        "study_match": "Q-03*",
        "kind": "scatter3d",
        "x_label": "Aggression",
        "y_label": "Generosity",
        "z_label": "Open Borders",
        "series": _behavior_series(d4),
    }
    p1 = views_dir / "q03-behavior-4roles-3d.yaml"
    p1.write_text(yaml.safe_dump(v1, sort_keys=False, allow_unicode=True), encoding="utf-8")
    written.append(p1)

    # 2. Crisp clustered diverse run in 3D Behavior Cube (SPEC-02)
    dc = by_key["poly_clustered"]
    v2 = {
        "id": "q03-behavior-clustered-3d",
        "title": "3D Behavior Clusters: Ecological Sorting Above Drift (Round 450)",
        "description": (
            f"Diverse-founder 31×31 survivor (σ={dc['sigma']}, loot={dc['loot']}, N={dc['n']}, "
            f"silhouette={dc['sil']:.3f}, F_ST={dc['fst']:.3f}, Gene PCA PR={dc['pr_gene']:.2f}/10). "
            "Shows crisp Trader vs Generalist/Raider separation with Hermits nearly absent."
        ),
        "study_match": "Q-03*",
        "kind": "scatter3d",
        "x_label": "Aggression",
        "y_label": "Generosity",
        "z_label": "Open Borders",
        "series": _behavior_series(dc),
    }
    p2 = views_dir / "q03-behavior-clustered-3d.yaml"
    p2.write_text(yaml.safe_dump(v2, sort_keys=False, allow_unicode=True), encoding="utf-8")
    written.append(p2)

    # 3. 3D Gene PCA comparing Diverse Clustered Lineages vs Identical Clones (SPEC-01)
    dm = by_key["mono_clones"]
    # Subsample identical clones deterministically to 180 points for snappy 60fps orbit
    mono_agents = dm["agents"][:: max(1, len(dm["agents"]) // 180)][:180]
    pca_series = [
        {
            "label": f"Identical Clones (PR={dm['pr_gene']:.2f}/10, F_ST=0.000)",
            "color": "#94a3b8",
            "mode": "scatter",
            "x": [a["p1"] for a in mono_agents],
            "y": [a["p2"] for a in mono_agents],
            "z": [a["p3"] for a in mono_agents],
            "sizes": [3.0] * len(mono_agents),
            "labels": [f"Clone Trader #{a['id']}" for a in mono_agents],
        }
    ]
    for gid, rname, color in ROLE_META:
        sub = [a for a in dc["agents"] if a["g"] == gid]
        if not sub:
            continue
        pca_series.append(
            {
                "label": f"Diverse · {rname} (PR={dc['pr_gene']:.2f}/10)",
                "color": color,
                "mode": "scatter",
                "x": [a["p1"] for a in sub],
                "y": [a["p2"] for a in sub],
                "z": [a["p3"] for a in sub],
                "sizes": [4.4] * len(sub),
                "labels": [f"Diverse {rname} #{a['id']} (agg={a['agg']}, gen={a['gen']})" for a in sub],
            }
        )
    v3 = {
        "id": "q03-gene-pca-clones-vs-diverse-3d",
        "title": "3D Gene Space (PCA): Diverse Lineages vs. Identical Clone Cloud",
        "description": (
            f"Normalized top-3 principal components of the 115-gene vectors at round 450 (31×31, σ=0.16, loot=0.75). "
            f"Toggle series pills to contrast the isotropic clone Trader cloud (PR={dm['pr_gene']:.2f}/10, F_ST={dm['fst']:.4f}) "
            f"against selection-compressed diverse lineages (PR={dc['pr_gene']:.2f}/10, F_ST={dc['fst']:.4f})."
        ),
        "study_match": "Q-03*",
        "kind": "scatter3d",
        "x_label": "Gene PC1",
        "y_label": "Gene PC2",
        "z_label": "Gene PC3",
        "series": pca_series,
    }
    p3 = views_dir / "q03-gene-pca-clones-vs-diverse-3d.yaml"
    p3.write_text(yaml.safe_dump(v3, sort_keys=False, allow_unicode=True), encoding="utf-8")
    written.append(p3)
    return written


def _render_spec03_figure(h5_path: Path, out_fig: Path) -> None:
    """Render a clean 2-panel (2D role boundaries + 3D trait cube) summary figure for SPEC-03."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with h5py.File(h5_path, "r") as fh:
        g4 = fh["poly_4roles"]
        agg4 = g4["aggression"][:]
        gen4 = g4["generosity"][:]
        opn4 = g4["open_borders"][:]
        gld4 = g4["guild"][:]
        n4 = int(g4.attrs["population"])

        gc = fh["poly_clustered"]
        aggc = gc["aggression"][:]
        genc = gc["generosity"][:]
        opnc = gc["open_borders"][:]
        gldc = gc["guild"][:]
        sil_c = float(gc.attrs["silhouette_beh"])
        fst_c = float(gc.attrs["fst_clear"])

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10.6, 4.7), dpi=180, facecolor="white")
    fig.suptitle(
        "Behavioral Role Profiles in Trait Space (Round 450, 31×31 Diverse-Founder Survivors)",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )

    # Panel A: 2D Aggression vs Generosity with exact Raider/Trader boundaries (All 4 Roles)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_facecolor("#fafafa")
    # Translucent Raider & Trader rule regions
    ax1.fill([0.50, 1.0, 1.0, 0.50], [0.0, 0.0, 1.0, 0.50], color="#ef4444", alpha=0.08, zorder=0)
    ax1.fill([0.0, 0.45, 1.0, 0.0], [0.45, 0.45, 1.0, 1.0], color="#14b8a6", alpha=0.08, zorder=0)
    ax1.plot([0.0, 1.0], [0.0, 1.0], ls="--", lw=0.9, color="#64748b", alpha=0.75)
    ax1.plot([0.50, 0.50], [0.0, 0.50], ls="--", lw=0.9, color="#64748b", alpha=0.75)
    ax1.plot([0.0, 0.45], [0.45, 0.45], ls="--", lw=0.9, color="#64748b", alpha=0.75)

    for gid, rname, color in ROLE_META:
        mask = gld4 == gid
        cnt = int(np.sum(mask))
        ax1.scatter(
            agg4[mask],
            gen4[mask],
            s=30,
            c=color,
            edgecolors="#1e293b",
            linewidths=0.4,
            alpha=0.88,
            label=f"{rname} ({cnt})",
            zorder=3,
        )

    ax1.text(0.69, 0.30, "Raider rule\n(agg > 0.50, agg > gen)", color="#b91c1c", fontsize=8, ha="right", va="bottom")
    ax1.text(0.27, 0.70, "Trader rule\n(gen > 0.45, open ≥ 0.45)", color="#0f766e", fontsize=8, ha="left", va="top")
    ax1.set_xlim(0.25, 0.71)
    ax1.set_ylim(0.28, 0.72)
    ax1.set_xlabel("Aggression (from gene behavior bars)", fontsize=9.5)
    ax1.set_ylabel("Generosity (from gene behavior bars)", fontsize=9.5)
    ax1.set_title(f"All 4 Coexisting Roles (σ=0.25, loot=1.50, N={n4})", fontsize=10, pad=8)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=8, frameon=True, framealpha=0.92)

    # Panel B: 3D Trait Cube (Aggression x Generosity x Open Borders) showing crisp clustered sorting
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.set_facecolor("white")
    for gid, rname, color in ROLE_META:
        mask = gldc == gid
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        ax2.scatter(
            aggc[mask],
            genc[mask],
            opnc[mask],
            s=36,
            c=color,
            edgecolors="#1e293b",
            linewidths=0.4,
            alpha=0.90,
            label=f"{rname} ({cnt})",
        )
    pad = 0.03
    ax2.set_xlim(max(0.0, float(aggc.min()) - pad), min(1.0, float(aggc.max()) + pad))
    ax2.set_ylim(max(0.0, float(genc.min()) - pad), min(1.0, float(genc.max()) + pad))
    ax2.set_zlim(max(0.0, float(opnc.min()) - pad), min(1.0, float(opnc.max()) + pad))
    ax2.set_xlabel("Aggression", fontsize=8.5, labelpad=4)
    ax2.set_ylabel("Generosity", fontsize=8.5, labelpad=4)
    ax2.set_zlabel("Open Borders", fontsize=8.5, labelpad=4)
    ax2.tick_params(labelsize=7.5)
    ax2.view_init(elev=22, azim=-52)
    ax2.set_title(
        f"3D Trait Clusters (σ=0.16, sil={sil_c:.3f}, F_ST={fst_c:.3f})",
        fontsize=10,
        pad=8,
    )
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.9)

    fig.text(
        0.5,
        0.015,
        "Interactive rotatable 3D views available in Compute & Data → Q-03 → Views (3): behavior cubes & 3D Gene PCA vs. identical clones.",
        ha="center",
        fontsize=8.3,
        color="#475569",
    )
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.13, top=0.86, wspace=0.16)
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Export Q-03 round-450 profile snapshots and interactive 3D views")
    ap.add_argument("--from-json", type=Path, default=None, help="Reuse precomputed replay JSON")
    ap.add_argument("--plot-only", action="store_true", help="Only render SPEC-03 summary figure from existing HDF5")
    ap.add_argument("--out-h5", type=Path, default=REPO_ROOT / "runs/wave1_q01_q04/q03_profile_snapshots.h5")
    ap.add_argument("--out-fig", type=Path, default=REPO_ROOT / "runs/wave1_q01_q04/figures/fig_spec03_role_profiles_3d.png")
    ap.add_argument("--views-dir", type=Path, default=REPO_ROOT / "lemmata/views")
    args = ap.parse_args()

    if args.plot_only:
        _render_spec03_figure(args.out_h5, args.out_fig)
        print(f"Rendered {args.out_fig}")
        return 0

    if args.from_json is not None and args.from_json.is_file():
        datasets = json.loads(args.from_json.read_text(encoding="utf-8"))
    else:
        with mp.Pool(len(SPECS)) as pool:
            datasets = pool.map(_run_one, SPECS)

    _write_h5(datasets, args.out_h5)
    written = _write_views(datasets, args.views_dir)
    _render_spec03_figure(args.out_h5, args.out_fig)

    metrics = {
        "snapshots": len(datasets),
        "poly_4roles_pop": next(d["n"] for d in datasets if d["key"] == "poly_4roles"),
        "poly_clustered_fst": next(d["fst"] for d in datasets if d["key"] == "poly_clustered"),
        "poly_clustered_pr_gene": next(d["pr_gene"] for d in datasets if d["key"] == "poly_clustered"),
        "mono_clones_pr_gene": next(d["pr_gene"] for d in datasets if d["key"] == "mono_clones"),
        "views_written": len(written),
    }
    print(f"Wrote {args.out_h5} and {[p.name for p in written]}")
    print(f"METRICS_JSON: {json.dumps(metrics)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
