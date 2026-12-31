---
id: GIFT-01
kind: numeric
title: Unconstrained gift blending collapses personality drive toward zero
status: accepted
summary: Under unconstrained [-1, 1] trait bounds, intermediate gift blending averages
  opposing traits toward zero and drives nearly all islands extinct (BT-007).
regime:
  bounds: free_genome_bounds=True vs False
  engine: v2_post_fix
  grid_size: 32x32
  premise: A-02
  rounds: '300'
artifacts:
- file: runs/wave1_q01_q04/figures/fig_gift01_norm_collapse.png
  role: figure
  label: 'Personality drive and survival versus gift persuasion strength α (fraction
    of giver personality blended per gift; 32×32 oasis maps, adoption 0.60, 16 runs/α
    pooled across visible and color-blind arms). Top: round-30 personality vector
    L2 norm, showing unconstrained [-1, 1] convex averaging collapsing drive 3.9×
    (5.69 → 1.47 at α = 0.30) while sign-locked traits stay steady (~5.0) and α =
    1.00 exact cloning restores norm (6.18). Bottom: 300-round island survival (%
    of 16 runs), falling to 1.25% pooled across the shaded collapse valley α = 0.03–0.60.'
- run_id: run-a39ee806
  role: run
  label: Haku 768-run Q-02 sweep (Stage 2A-FreeBounds)
- run_id: run-43dd9d52
  role: run
  label: GIFT-01 norm-collapse render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q02_chromodynamics.h5
  role: data
  label: Stage 2A free-bounds vs sign-locked controls
- file: scripts/explore/run_q02_chromodynamics.py
  role: script
  label: Q-02 chromodynamics sweep script
  anchor: measure_chromodynamics
- file: evolutionary/island.py
  role: script
  label: Gift persuasion parameter blending
  anchor: _offer
- doi: 10.1177/0022002797041002001
  role: citation
  label: Axelrod (1997) J. Conflict Resolut.
conventions_sha256: null
curated_by: agent
cluster: Borders And Tribes
created_at: '2026-12-31T18:32:03+00:00'
updated_at: '2026-12-31T20:08:30+00:00'
edges:
- target: A-02
  kind: assumes
  note: Uses exact trait bounds and gift blending hook
- target: D-01
  kind: depends_on
  note: Identifies free-bounds blending collapse boundary
---

When personality traits can take both positive and negative values, repeatedly blending a receiver's habits partway toward a giver's habits creates an unexpected mathematical trap. Opposing signs cancel out under convex averaging, shrinking overall personality magnitude nearly fourfold within thirty rounds until decisions drop below action thresholds and islands freeze to death.

Two controls prove convex averaging is the exact culprit. At full copying (`α = 1.00`), replacing a receiver's traits wholesale avoids sign cancellation and restores full personality strength; keeping traits inside biologically signed intervals likewise keeps personality magnitude steady across all persuasion levels.

### Technical details

- **Sweep scope (`run-a39ee806`, Stage 2A-FreeBounds vs matched SignLocked, 256 runs on Haku):** `32 × 32` oasis maps ($N_0 = 64$, `color_adopt_prob = 0.60`, 8 values of `parameter_influence` $\alpha \in [0, 1]$ × 2 `color_visible` × 8 seeds = 16 runs/α, 300 rounds).
- **Norm-collapse mechanism (logged in `BT-007`):** Under `free_genome_bounds=True`, round-30 mean genome L2 norm drops `3.87×` (`5.69 -> 1.47` at $\alpha = 0.30$), collapsing 300-round survival to `1.25%` pooled across $\alpha \in [0.03, 0.60]$ (`1/80` runs). Exact cloning ($\alpha = 1.00$) restores round-30 L2 to `6.18` (though survival stays low at `1/16`), whereas `free_genome_bounds=False` preserves round-30 L2 (`4.81–5.38`, survival `43/128 = 33.6%` at matched `color_adopt_prob = 0.60`; `4.84–5.37`, `136/384 = 35.4%` across all 3 adoption levels).
