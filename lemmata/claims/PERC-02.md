---
id: PERC-02
kind: numeric
title: Evolving borders lock into starting bias rather than self-tuning
status: accepted
summary: Evolving borders show strong starting-condition hysteresis instead of universal
  self-tuning, while flat-map extinction behaves as a sharp demographic cliff.
regime:
  engine: v2_post_fix
  grid_sizes: 24x24, 31x31
  premise: A-02
  rounds: '400'
  universality: bimodal_Allee_cliff_not_DP
artifacts:
- file: runs/wave1_q01_q04/figures/fig_perc02_border_hysteresis.png
  role: figure
  label: 'Evolving-border openness and survival across border-opening decision thresholds
    (0.50, 0.80, 1.00, 1.30) on 31×31 oasis maps (14 seeds/point, 400 rounds) for
    locked (−0.80), neutral (0.00), and wide-open (+0.80) starting biases. Top: late-run
    evolved open-border fraction per directed pair versus the static weak tipping
    point p_c = 0.10 (dashed), showing starting-bias lock-in across thresholds while
    neutral (0.085) and wide-open (0.139) starts prune near p_c at the default threshold
    1.00. Bottom: 400-round island survival (% of 14 runs).'
- run_id: run-ff7c9e41
  role: run
  label: Mononoke 932-run Q-01 sweep (Stages 1B & 1C)
- run_id: run-59884817
  role: run
  label: PERC-02 hysteresis figure render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q01_percolation.h5
  role: data
  label: Stages 1B hysteresis & 1C DP check (464 runs)
- file: scripts/explore/run_q01_percolation.py
  role: script
  label: Q-01 hysteresis and DP sweep script
  anchor: measure_clear_graph
- file: evolutionary/land.py
  role: script
  label: Owner border passage decision gate
- doi: 10.1038/nature21723
  role: citation
  label: Allen et al. (2017) Nature
- doi: 10.1103/PhysRevLett.102.058105
  role: citation
  label: Van Segbroeck et al. (2009) PRL
- doi: 10.1016/j.physrep.2007.04.004
  role: citation
  label: Szabo & Fath (2007) Phys. Rep.
conventions_sha256: null
curated_by: agent
cluster: Borders And Tribes
created_at: '2026-12-31T18:32:03+00:00'
updated_at: '2026-12-31T20:08:29+00:00'
edges:
- target: A-02
  kind: assumes
  note: Uses clean founder states and exact border gate
- target: PERC-01
  kind: depends_on
  note: Compares evolved openness to static tipping point
---

Contrary to pure self-organized criticality, letting border-opening genes evolve does **not** drive every island to the same tipping point. Over four hundred rounds, the innate opening bias barely moves from its initial setting, so islands started behind locked doors stay trapped in tiny pockets while low-threshold worlds remain wide open.

What *does* pull neutral and wide-open starts down near the corridor edge at the default decision threshold is relational pruning paired with local clustering: residents close doors to strangers while keeping passages open among trait-similar neighbors. On flat maps without oases, extinction never follows smooth power-law decay—populations either plunge rapidly or rebound sharply past a mating-density cliff.

### Technical details

- **Sweep scope (`run-ff7c9e41`, Stages 1B & 1C, 464 runs on Mononoke):** Stage 1B (336 runs): `init_clear_bias` $\in \{-0.80, 0.00, +0.80\}$ × `decision_threshold` $\in \{0.50, 0.80, 1.00, 1.30\}$ × $L \in \{24, 31\}$ × 14 seeds × 400 rounds. Stage 1C (128 runs): `attack_cost` $\in [0, 3]$ × 16 seeds × 400 rounds on $31 \times 31$ flat terrain.
- **Hysteresis & assortativity ($L = 31$, default threshold `1.00`):** Innate `clear` bias stays pinned (`-0.80 -> -0.78`, `0.00 -> -0.01`, `+0.80 -> +0.81`). Open-edge assortativity is strongly positive for both generosity and aggression in sparse phases (`r_offer = +0.24` to `+0.58`, `r_attack = +0.19` to `+0.40`) and vanishes in the wide-open phase (`threshold = 0.50`: `r ≈ 0`).
- **Non-DP flat-map cliff (Stage 1C):** Density trajectories $\rho(t)$ over $t \in [20, 200]$ split bimodally between rapid collapse (slopes `-2.32` and `-2.65` at `attack_cost = 0.00, 0.50`, `0/16` survive), mixed collapse-vs-rebound at `attack_cost = 0.25` (`1/16` survives, ensemble slope `-0.56`), and sharp rebound (surviving slopes `+0.79` to `+1.77` for `attack_cost >= 0.75`), ruling out continuous 2+1D Directed Percolation ($\delta_{\text{DP}} \approx 0.451$).
- **Opt-in switch & anchor:** `init_clear_bias` in `evolutionary/island.py:Island.__init__` (default `None`).
