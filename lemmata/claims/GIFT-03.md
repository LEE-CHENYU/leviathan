---
id: GIFT-03
kind: numeric
title: Betrayal splits stay exponentially bounded under local clustering
status: accepted
summary: Across 35,732 betrayal splits, coalition drops stay exponentially bounded
  in the body, while paired color-blind controls show spatial clustering drives most
  bias.
regime:
  avalanche_tail: discrete_exponential_body_steep_rare_tail
  engine: v2_post_fix
  grid_sizes: 28x28, 32x32, 44x44
  premise: A-02
artifacts:
- file: runs/wave1_q01_q04/figures/fig_gift03_schism_tail_and_control.png
  role: figure
  label: 'Complementary CDF (log scale) of coalition drop size ΔS (members lost in
    a betrayal split) across 35,732 pooled integer schism events on 32×32 and 44×44
    sign-locked oasis islands (median ΔS = 2, 99th percentile = 7). Exact discrete
    exponential fit (dashed blue, λ = 0.734) decisively beats discrete power law in
    the body (ΔS ≥ 1 Vuong z = −46.6; ΔS ≥ 2 z = −1.92), crossing over at ΔS ≥ 3 (top
    22.2%, dotted red) to a steep finite-variance exact Hurwitz-zeta power-law tail
    (γ = 4.01, z = +11.6; γ = 3.85, z = +5.1 at ΔS ≥ 5). Inset summarizes the 28×28
    paired color-blind control (n = 42 pairs): net tag bias ΔΠ = +0.031 (p = 0.534,
    NS).'
- run_id: run-a39ee806
  role: run
  label: Haku 768-run Q-02 sweep (35,732 schism events)
- run_id: run-1d717922
  role: run
  label: Haku 120-run bounded parochialism control
- run_id: run-387066e5
  role: run
  label: GIFT-03 schism CCDF figure render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q02_chromodynamics.h5
  role: data
  label: 35,732 discrete schism drop events
- hdf5_path: runs/wave1_q01_q04/q02_parochialism_control.h5
  role: data
  label: 120-run visible vs color-blind excess parochialism
- file: scripts/explore/q02_parochialism_check.py
  role: script
  label: Bounded excess parochialism script
  anchor: _worker_pi
- doi: 10.1103/PhysRevE.74.056108
  role: citation
  label: Holme & Newman (2006) PRE
- doi: 10.1371/journal.pone.0000270
  role: citation
  label: Traulsen & Nowak (2007) PLoS ONE
conventions_sha256: null
curated_by: agent
cluster: Borders And Tribes
created_at: '2026-12-31T18:32:03+00:00'
updated_at: '2026-12-31T18:41:41+00:00'
edges:
- target: A-02
  kind: assumes
  note: Uses exact color reset and candidate neighbor sets
- target: F-09
  kind: depends_on
  note: Tests F-09 spatial assortment with color-blind control
---

Even when empires fracture rapidly under gift persuasion, civil wars do not erupt into scale-free map-wide avalanches. Almost all betrayal splits remain small and localized, with a steep finite-variance tail among larger splits (99% lose at most seven members).

Likewise, apparent in-group favoritism does not require visible team flags. Comparing visible-banner islands against paired color-blind controls over exact neighbor candidate sets reveals only a small, statistically non-significant net tag effect—confirming that local spatial clustering explains most apparent team loyalty.

### Technical details

- **Discrete schism distribution (`run-a39ee806`, `35,732` integer drops across `32 × 32` & `44 × 44`):** Exact discrete PMF Vuong tests (discrete exponential vs Hurwitz-zeta power law) decisively favor exponential across all events $\Delta S \ge 1$ ($\lambda = 0.734$, Vuong $z = -46.56$) and marginally for $\Delta S \ge 2$ ($n = 18,054$, $z = -1.92$, $p = 0.055$); crossing over at $\Delta S \ge 3$ (`top 22.2%`, $n = 7,941$, $\gamma = 4.01$, $z = +11.64$; continuing at $\Delta S \ge 4$, $\gamma = 3.96, z = +8.67$, and $\Delta S \ge 5$, `top 3.9%`, $n = 1,385$, $\gamma = 3.849, z = +5.13$) to a steep finite-variance discrete power-law tail ($\gamma > 3$ throughout).
- **Bounded parochialism control (`run-1d717922`, `q02_parochialism_control.h5`, 120 runs on `28 × 28`, 250r):** Measuring excess same-color offer and different-color raid shares over exact unique neighbor pairs (`clear + self_blocked + neighbor_blocked`) yields non-significant net tag bias across `n = 42` testable paired runs ($\Delta\Pi = +0.031$, $t = +0.63$, $p = 0.534$) and across the `n = 8` pairs surviving all 250 rounds ($\Delta\Pi = +0.154$, $p = 0.450$), confirming `F-09`.
