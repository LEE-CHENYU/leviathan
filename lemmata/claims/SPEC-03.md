---
id: SPEC-03
kind: numeric
title: Diverse founders sort into four behavioral roles in trait space
status: draft
summary: Mapping live round-450 agents in 3D behavior and gene space separates Traders,
  Raiders, Hermits, and Generalists cleanly above identical-clone drift.
regime:
  engine: v2_post_fix
  grid_size: 31x31
  premise: A-02
  rounds: '450'
  views: 3 interactive 3D scatter views
artifacts:
- file: runs/wave1_q01_q04/figures/fig_spec03_role_profiles_3d.png
  role: figure
  label: 'Round-450 agent behavior profiles on 31×31 diverse-founder oasis survivors
    classified from their 5 gene-derived behavior bars into Raider (agg > 0.50 & agg
    > gen), Trader (gen > 0.45, gen ≥ agg, open ≥ 0.45), Hermit (open < 0.45 & agg
    ≤ 0.50), and Generalist (balanced middle). Left: 2D Aggression vs Generosity slice
    with exact Raider/Trader rule boundaries on the rare all-four-role island (σ =
    0.25, loot = 1.50, N = 187: 10 Raiders, 115 Traders, 35 Hermits, 27 Generalists;
    Hermits overlap Traders in 2D because they separate along Open Borders). Right:
    3D trait cube (Aggression × Generosity × Open Borders) for the crisp clustered
    survivor (σ = 0.16, loot = 0.75, N = 117, sil = 0.302, F_ST = 0.381: 4 Raiders,
    75 Traders, 1 Hermit, 37 Generalists). Interactive rotatable 3D views live in
    Compute & Data → Q-03 → Views.'
- run_id: run-79e55632
  role: run
  label: Q-03 round-450 agent profile & 3D view export
- run_id: run-92dcb60d
  role: run
  label: SPEC-03 2D/3D role profiles figure render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q03_profile_snapshots.h5
  role: data
  label: Per-agent 5D behavior profiles, 3D gene PCA & 31x31 role maps
- file: lemmata/views/q03-behavior-4roles-3d.yaml
  role: data
  label: 'Interactive 3D Behavior Cube: All 4 coexisting roles'
- file: lemmata/views/q03-behavior-clustered-3d.yaml
  role: data
  label: 'Interactive 3D Behavior Clusters: Ecological sorting (sil=0.302)'
- file: lemmata/views/q03-gene-pca-clones-vs-diverse-3d.yaml
  role: data
  label: 'Interactive 3D Gene PCA: Diverse lineages vs. Identical Clones'
- file: scripts/explore/export_q03_profile_views.py
  role: script
  label: Q-03 profile snapshot & 3D view export script
  anchor: _render_spec03_figure
conventions_sha256: null
cluster: Societies And Geography
created_at: '2026-12-31T21:26:55+00:00'
updated_at: '2026-12-31T21:26:55+00:00'
edges:
- target: SPEC-01
  kind: depends_on
  note: Visualizes role clusters inside diverse lineages versus clones
---

Every resident shares the same continuous genome rather than hard-coded role types, yet plotting living agents by their behavior scores reveals four intuitive playstyles: **Raiders** (high aggression, attacking neighbors), **Traders** (generous with open borders), **Hermits** (peaceful behind closed borders), and **Generalists** (balanced middle profiles).

In three-dimensional behavior and gene space, diverse-founder worlds organize into visible clusters—usually Traders paired with Generalists and Raiders while Hermits stay rare except at high mutation and raid loot—whereas identical clones collapse into a single round cloud of Traders with zero border separation. All three interactive rotatable 3D views live under Compute & Data → Q-03 → Views.

### Technical details

- **Role rules (`classify_guild` in `run_q03_branching_rps.py`):** Computed from each agent's 5 sigmoid personality bars (`aggression`, `generosity`, `open_borders`, `land_sharing`, `family`): Raider (`aggression > generosity` and `aggression > 0.50`), Trader (`generosity >= aggression`, `generosity > 0.45`, `open_borders >= 0.45`), Hermit (`open_borders < 0.45` and `aggression <= 0.50`), and Generalist (remaining profiles).
- **Round-450 snapshots (`run-79e55632`, `q03_profile_snapshots.h5`, 4 exact `31 × 31` replays):**
  - `poly_clustered` ($\sigma = 0.16, \text{loot} = 0.75, N = 117$): `4` Raiders, `75` Traders, `1` Hermit, `37` Generalists (`sil = 0.302`, $F_{ST} = 0.3810$, Gene PCA PR `3.35/10`).
  - `poly_4roles` ($\sigma = 0.25, \text{loot} = 1.50, N = 187$): rare all-four coexistence (`10` Raiders, `115` Traders, `35` Hermits, `27` Generalists; `sil = 0.144`, $F_{ST} = 0.0236$, PR `8.39/10`).
  - `poly_crisp` ($\sigma = 0.04, \text{loot} = 0.75, N = 193$): low-mutation lineages (`186` Raiders, `6` Traders, `0` Hermits, `1` Generalist; `sil = 0.441`, $F_{ST} = 0.1495$, PR `1.25/10`).
  - `mono_clones` ($\sigma = 0.16, \text{loot} = 0.75, N = 460$): `460/460` Traders (`F_ST = 0.0000`, isotropic PR `9.87/10`).
- **Pinned interactive 3D views (`lemmata/views/q03-*.yaml`):** `q03-behavior-4roles-3d.yaml` (all 4 roles in `Aggression × Generosity × Open Borders`), `q03-behavior-clustered-3d.yaml` (crisp sorting in 3D behavior cube), and `q03-gene-pca-clones-vs-diverse-3d.yaml` (top-3 Gene PCA contrasting diverse lineages vs. clone cloud).
