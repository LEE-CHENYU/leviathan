---
id: PERC-01
kind: numeric
title: Open borders cross a sharp tipping point where survival peaks
status: accepted
summary: Fixed-door controls show a scale-invariant border-opening tipping point where
  connected clusters first span the map and oasis survival reaches its peak.
regime:
  control: static_clear_prob
  engine: v2_post_fix
  grid_sizes: 20x20, 26x26, 31x31
  premise: A-02
  rounds: '300'
artifacts:
- file: runs/wave1_q01_q04/figures/fig_perc01_static_tipping_point.png
  role: figure
  label: 'Static open-border sweep across fixed per-pair probability p (0 = lockdown,
    1 = wide open; oasis maps, 12 seeds/point, 300 rounds). Top: 300-round island
    survival (% of 12 runs) on 20×20, 26×26, and 31×31 maps, peaking in the shaded
    corridor band p = 0.15–0.35 (72% mean on 31×31). Middle: largest one-way (solid)
    and two-way mutual (dashed) connected border cluster (% of living residents, 31×31).
    Bottom: finite-cluster susceptibility χ (mean non-giant cluster size) sharpening
    at the scale-invariant weak tipping point p_c = 0.10 (dashed) across 20×20 to
    31×31, with two-way spanning at p = 0.20 (dotted).'
- run_id: run-ff7c9e41
  role: run
  label: Mononoke 932-run Q-01 sweep (Stage 1A)
- run_id: run-f704da6a
  role: run
  label: PERC-01 figure render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q01_percolation.h5
  role: data
  label: Stage 1A static percolation control (468 runs)
- file: scripts/explore/run_q01_percolation.py
  role: script
  label: Q-01 percolation sweep script
  anchor: measure_clear_graph
- file: shared/land.py
  role: script
  label: Recursive border passage traversal
  anchor: _find_neighbors
- doi: 10.1038/359826a0
  role: citation
  label: Nowak & May (1992) Nature
- doi: 10.1038/nature04605
  role: citation
  label: Ohtsuki et al. (2006) Nature
- doi: 10.1103/PhysRevE.85.037101
  role: citation
  label: Wang, Szolnoki & Perc (2012) PRE
conventions_sha256: null
curated_by: agent
cluster: Borders And Tribes
created_at: '2026-12-31T18:32:02+00:00'
updated_at: '2026-12-31T20:08:29+00:00'
edges:
- target: A-02
  kind: assumes
  note: Uses incremental overlaps and deduplicated border search
- target: D-01
  kind: depends_on
  note: Tests border-passage tipping points in oasis worlds
---

Holding border openness fixed with a random gate cleanly separates topology from evolution. Below roughly one open border in ten, residents stay trapped in tiny pockets and starve out from isolation; once open borders cross that narrow threshold, a map-spanning corridor suddenly forms and island survival climbs sharply.

Opening borders all the way backfires. Across the intermediate corridor band, residents can reach mates and trading partners without exposing themselves to every raider on the map; once wide-open highways connect the whole island, effective neighbor count explodes and survival and population fall sharply again.

### Technical details

- **Control sweep (`run-ff7c9e41`, Stage 1A, 468 runs on Mononoke):** `A-02` `modern` oases across 13 fixed `static_clear_prob` values $p \in [0, 1]$ × 3 scales $L \in \{20, 26, 31\}$ ($L^2 \le 1000$ exact `component_graph` path) × 12 seeds × 300 rounds.
- **Scale-invariant thresholds:** Finite-cluster susceptibility $\chi_{\text{WCC}}$ peaks identically at $p_c^{\text{WCC}} = 0.10$ across $L = 20, 26, 31$ (sharpening to $\chi_{\max} = 4.73$ at $L = 31$); mutual two-way spanning peaks at $p_c^{\text{SCC}} = 0.20$.
- **Ecological optimum vs wide-open cost ($L = 31$):** Total lockdown kills `0/36` islands across scales; survival averages `71.7%` across $p \in [0.15, 0.35]$ (surviving $N_{\text{end}} = 310\text{–}348$) and drops to `41.7%` (unconditional $N_{\text{end}} = 87.4$) at $p = 1.00$ as shortcut distance ratio compresses from `0.73` to `0.19`.
- **Opt-in switch & anchor:** `static_clear_prob` in `evolutionary/island.py:Island.get_neighbors` and `evolutionary/land.py:Land._allows_passage` (default `None`).
