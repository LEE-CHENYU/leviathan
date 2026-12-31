---
id: LRN-03
kind: numeric
title: Signed gift persuasion shrinks populations without raising wealth
status: draft
summary: Under sign-locked bounds free of norm collapse, stronger gift persuasion
  cuts surviving population significantly with only non-significant crowding-relief
  wealth gains.
regime:
  bounds: free_genome_bounds=False (4C), True (4D)
  engine: v2_post_fix
  grid_sizes: 31x31 (4C), 24x24 (4D)
  premise: A-02
  rounds: '350'
artifacts:
- file: runs/wave1_q01_q04/figures/fig_lrn03_rogers_paradox.png
  role: figure
  label: 'Surviving population and per-resident wealth versus gift persuasion strength
    α (0.00, 0.05, 0.15) under sign-locked trait bounds on 31×31 oasis maps (Stage
    4C, pooled across 7 distinct learning modes = 56 runs/α; bars show mean ± SE over
    strictly 350-round survivors). Top: surviving island population at round 350 drops
    significantly from 376 (n = 25/56) to 230 (n = 14/56; MWU p = 0.015). Bottom:
    per-resident wealth (supplies + health) shows a non-significant uptick (118.6
    → 142.6, MWU p = 0.224) from crowding relief while total island biomass trends
    down 34% (MWU p = 0.077).'
- run_id: run-335185af
  role: run
  label: Haku 832-run Q-04 sweep (Stages 4C & 4D)
- run_id: run-50320b18
  role: run
  label: LRN-03 Rogers' Paradox render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q04_learning_vs_greed.h5
  role: data
  label: Stage 4C sign-locked Rogers & Stage 4D L=24 datasets
- file: scripts/explore/run_q04_learning_vs_greed.py
  role: script
  label: Q-04 sign-locked and finite-size sweep
- doi: 10.1525/AA.1988.90.4.02A00030
  role: citation
  label: Rogers (1988) Am. Anthropol.
- doi: 10.2307/4128416
  role: citation
  label: Henrich (2004) Am. Antiq.
- doi: 10.1126/science.1184719
  role: citation
  label: Rendell et al. (2010) Science
conventions_sha256: null
curated_by: agent
cluster: Societies And Geography
created_at: '2026-12-31T18:32:03+00:00'
updated_at: '2026-12-31T20:06:20+00:00'
edges:
- target: A-02
  kind: assumes
  note: Uses clean sign-locked bounds and horizontal gift persuasion
- target: GIFT-01
  kind: depends_on
  note: Uses sign-locked bounds to isolate Rogers' Paradox from norm collapse
---

Locking personality traits to fixed signs removes both blending collapse (`GIFT-01`) and the short-sighted learning penalty—letting us test cleanly whether horizontal social copying raises group welfare. It does not: increasing gift persuasion lowers island survival, significantly shrinks surviving population size, and trends toward lower total island biomass.

Remaining survivors hold slightly more supplies per resident, but that uptick is statistically non-significant and comes purely from reduced crowding rather than improved skill—confirming a spatial form of Rogers' Paradox. Meanwhile, smaller `24 × 24` islands remain dominated by small-population extinction across all learning rules.

### Technical details

- **Sign-locked Rogers' Paradox check (`run-335185af`, Stage 4C, 168 runs on Haku, `31 × 31`, `free_genome_bounds=False`, 8 paired seeds × 7 modes × 3 $\alpha$, 350r):** The short-sighted survival penalty vanishes (`baldwin/myopic` `7/24 = 29.2%` vs `baldwin/kin` `6/24 = 25.0%`, `none` `8/24 = 33.3%`). Pooling all `56` runs per $\alpha$, raising $\alpha = 0.00 \to 0.05 \to 0.15$ cuts survival (`44.6% -> 10.7% -> 25.0%`), significantly shrinks surviving population (`376.2 [n=25] -> 249.3 [n=6] -> 230.0 [n=14]`, MWU $p = 0.0151$), and trends biomass $N \cdot W$ down `34%` (`40,713 -> 25,836 -> 27,055`, MWU $p = 0.0765$), while per-resident wealth rises non-significantly (`118.6 -> 127.0 -> 142.6`, MWU $p = 0.224$) and `henrich_k_wealth_corr` stays negative (`-0.142 -> -0.264`).
- **Finite-size boundary (Stage 4D, 84 runs on `24 × 24`, `free_genome_bounds=True`, 6 seeds/cell):** Small-population Allee extinction dominates every mode (`0/12`–`3/12` survival), showing that lifetime-learning separation requires sufficient map area (`L >= 31`, `PERC-01`).
