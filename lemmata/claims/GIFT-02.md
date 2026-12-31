---
id: GIFT-02
kind: numeric
title: Signed gift persuasion fragments empires into sharper tribes
status: accepted
summary: Under sign-locked trait bounds, stronger gift persuasion splinters surviving
  empires into four times as many sharper tribes and eliminates aggressive impostors.
regime:
  bounds: free_genome_bounds=False
  engine: v2_post_fix
  grid_sizes: 32x32, 44x44
  premise: A-02
  rounds: '300'
artifacts:
- file: runs/wave1_q01_q04/figures/fig_gift02_empire_fragmentation.png
  role: figure
  label: 'Coalition fragmentation and trait alignment versus gift persuasion strength
    α under sign-locked trait bounds, restricted strictly to 300-round surviving visible-color
    oasis islands on 32×32 (solid, n = 4–14 of 24/α across 3 adoption levels) and
    44×44 (dashed, n = 1–5 of 6/α, adoption 0.45). Top: largest team share (% of living
    residents). Middle: effective number of coexisting teams (exp color entropy).
    Bottom: between-team personality alignment R² (% of 5-axis variance explained
    by team banner), with impostors dropping to 0.0% for α ≥ 0.15 on 32×32.'
- run_id: run-a39ee806
  role: run
  label: Haku 768-run Q-02 sweep (Stages 2A-SL & 2B)
- run_id: run-2be128b0
  role: run
  label: GIFT-02 fragmentation render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q02_chromodynamics.h5
  role: data
  label: Sign-locked L=32, L=44 & Trojan invasion datasets
- file: scripts/explore/run_q02_chromodynamics.py
  role: script
  label: Q-02 fragmentation & Trojan script
  anchor: measure_chromodynamics
- doi: 10.1103/PhysRevLett.85.3536
  role: citation
  label: Castellano, Marsili & Vespignani (2000) PRL
- doi: 10.1038/35106555
  role: citation
  label: Riolo, Cohen & Axelrod (2001) Nature
- doi: 10.1073/pnas.1406840111
  role: citation
  label: Dimitriu et al. (2014) PNAS
conventions_sha256: null
curated_by: agent
cluster: Borders And Tribes
created_at: '2026-12-31T18:32:03+00:00'
updated_at: '2026-12-31T20:08:30+00:00'
edges:
- target: A-02
  kind: assumes
  note: Uses exact team colors and unbiased birth banners
- target: GIFT-01
  kind: depends_on
  note: Requires sign-locked bounds to avoid norm collapse
---

Once trait bounds stay sign-locked so blending preserves decision strength, turning up gift persuasion produces the exact opposite of a unified empire. Rather than merging the island under one banner, stronger persuasion fractures big coalitions into roughly four times as many smaller, rapidly rotating tribes whose members share far tighter behavioral identity.

Persuasion also purges impostors: aggressive raiders wearing cooperative team banners vanish completely above moderate persuasion strength because repeated gifting rapidly realigns receivers' habits with their tribe's norms—a pattern reproduced on both medium and large oasis maps.

### Technical details

- **Sweep scope (`run-a39ee806`, Stage 2A-SignLocked & 2B, 640 runs on Haku):** `free_genome_bounds=False` across `32 × 32` (`384` runs: 8 $\alpha$ × 3 `color_adopt_prob` × 2 visibility × 8 seeds), `44 × 44` (`96` runs: 8 $\alpha$ × 2 visibility × 6 seeds), and Stage 2B Trojan invasion (`160` runs).
- **Survivor-only fragmentation (strictly 300-round surviving visible runs, excluding dying `R^2 = 1` artifacts):** On `32 × 32` (`n = 4–14/24` per $\alpha$), largest-team share falls `4.1×` (`80.5% -> 19.8%` at $\alpha = 0.60$), effective team count $N_{\text{eff}}$ rises `4.0×` (`3.49 -> 13.96`), team-personality $R^2$ triples (`19.1% -> 59.7%`; mutual info `0.217 -> 0.889`), leader tenure drops `12.8×` (`40.7 -> 3.2` rounds), and falsebeard load hits `0.0000` identically for $\alpha \ge 0.15$.
- **Large-scale & Trojan checks:** `44 × 44` survivors (`n = 1–5/6`) reproduce empire splitting (`78.3% -> 20.4%–36.5%`, $N_{\text{eff}}: 5.22 \to 22.19$). Exploratory Stage 2B (`valid_invasion == 1`: `n = 10` valid runs from `2` unique host seeds × `5 α` under `fresh_schism_color=True`, and `n = 25` valid runs from `5` unique host seeds × `5 α` under `False`) confirms fresh-color betrayers never persist 50 rounds (`0/10`) while non-fresh splits dissolve low-share hosts (`25/25`).
