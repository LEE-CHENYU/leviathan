---
id: SPEC-02
kind: numeric
title: Diverse lineages form two-way patches without three-way cycles
status: draft
summary: Diverse founders keep behavioral clustering well above neutral drift yet
  never spin three-way rock-paper-scissors spirals, settling into two-way patches
  instead.
regime:
  engine: v2_post_fix
  grid_sizes: 31x31, 40x40
  premise: A-02
  rounds: '450'
  rps_spirals: absent_coarsening_two_way_patches
artifacts:
- file: runs/wave1_q01_q04/figures/fig_spec02_no_rps_spirals.png
  role: figure
  label: 'Behavioral clustering and three-way cycle flux across birth mutation step
    size σ (450 rounds, oasis maps, pooled across 3 raid-loot levels). Top: behavioral
    cluster separation (best GMM silhouette) for diverse-founder survivors (31×31
    n = 11–14 of 30/σ; 40×40 star at σ = 0.16, 13/18 survivors) clearly above the
    matched neutral random-drift null (dotted). Bottom: directed three-way RPS cycle
    flux (fraction of tile turnover), staying near zero in diverse founders (0.006
    on 40×40) and identically 0.000 in identical clones, with 3-guild vortices suppressed
    at 0.61× null on 40×40.'
- run_id: run-cd41b08b
  role: run
  label: Mononoke 276-run Q-03 main sweep
- run_id: run-f0669895
  role: run
  label: SPEC-02 clustering & RPS render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q03_branching_rps.h5
  role: data
  label: Behavioral clustering, RPS flux & vortex diagnostics
- file: scripts/explore/run_q03_branching_rps.py
  role: script
  label: Q-03 RPS and spatial vortex script
  anchor: measure_branching_and_spatial
- file: evolutionary/analyzer.py
  role: script
  label: Policy clustering and PCA diagnostics
  anchor: monster_array
- doi: 10.1103/PhysRevLett.89.118101
  role: citation
  label: Szabo & Hauert (2002) PRL
- doi: 10.1038/nature06095
  role: citation
  label: Reichenbach, Mobilia & Frey (2007) Nature
- doi: 10.1098/rsif.2014.0735
  role: citation
  label: Szolnoki et al. (2014) J. R. Soc. Interface
conventions_sha256: null
curated_by: agent
cluster: Societies And Geography
created_at: '2026-12-31T18:32:03+00:00'
updated_at: '2026-12-31T21:26:55+00:00'
edges:
- target: A-02
  kind: assumes
  note: Uses gentle mutation and unlocked personality traits
- target: SPEC-01
  kind: depends_on
  note: Analyzes guild cycling among standing-variation lineages
- target: SPEC-03
  kind: depends_on
  note: Tests whether these four behavioral roles cycle in three-way waves
---

Even when islands begin with rich genetic variety and generous raid loot, competing strategies never lock into spinning three-way rock-paper-scissors waves. Diverse survivors stay cleanly clustered in behavior above matched random-drift controls, confirming real ecological sorting among Traders, Raiders, and Generalists.

Yet the third corner of the classic rock-paper-scissors triangle—reclusive Hermits—remains nearly absent. Territorial replacement is overwhelmingly a back-and-forth tug-of-war between Traders and Raiders/Generalists, and three-role spatial meeting points are actually rarer than random shuffling on large maps, pointing to coarsening two-way patches rather than cyclic spirals.

### Technical details

- **Clustering vs neutral drift (`run-cd41b08b`, strictly 450-round polymorphic survivors):** On `31 × 31` (`n = 50` late-sample / `n = 49` neutral null of `51` survivors), behavioral GMM separation stays well above matched drift (`silhouette = 0.258–0.328`, pooled `0.292` vs null `0.164`; `K_beh = 1.00–1.63` vs null `1.00`). On `40 × 40` (`13/18` survivors at $\sigma = 0.16$), silhouette reaches `0.346` vs null `0.157`. (Note: in identical clones, forced $k \ge 2$ silhouette reaches `0.246` purely from sigmoid boundary saturation even when BIC median is $K_{\text{beh}} = 1.00$ (mean `1.08`; identically `1.00` for $\sigma \le 0.08$).)
- **Absence of RPS cycles & suppressed vortices:** Directed 3-cycle RPS circulation stays near zero (`0.000–0.046`, pooled `0.013` on `31 × 31`; `0.006` on `40 × 40`; identically `0.000` in `31 × 31` clones). Among `6/13` `40 × 40` survivors with non-zero shuffled-null 3-guild plaquettes (`n = 2`/loot), observed vortices are suppressed below shuffled expectation (`0.42–0.86×`, pooled `0.61×`), and `loot = 1.50` turnover is near-symmetric Raider $\leftrightarrow$ Trader (`4,788` vs `4,269`; Hermit entries `13–210`).
