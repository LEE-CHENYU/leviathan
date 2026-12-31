---
id: SPEC-01
kind: numeric
title: Identical clones remain one Trader cloud without splitting roles
status: draft
summary: Viable identical-clone islands never branch into separate roles across 192
  thriving runs, whereas diverse random founders preserve thousandfold stronger lineage
  divergence.
regime:
  branching: absent_in_monomorphic
  engine: v2_post_fix
  grid_sizes: 24x24, 31x31, 40x40
  premise: A-02
  rounds: '450'
artifacts:
- file: runs/wave1_q01_q04/figures/fig_spec01_clones_vs_standing_variation.png
  role: figure
  label: 'Genetic divergence and effective trait dimension across birth mutation step
    size σ (450 rounds, oasis maps, pooled across 3 raid-loot levels) comparing diverse-founder
    survivors (31×31 n = 11–14 of 30/σ; 40×40 star at σ = 0.16, 13/18 survivors) against
    viable open-border identical-clone runs (31×31 and 24×24, 24/24 survival per σ).
    Top: genetic divergence F_ST across open-border components (~0.00005 in clones
    vs 0.068–0.176 in diverse founders). Bottom: gene-space effective dimension (PCA
    participation ratio out of top 10 PCs), flat at ~9.86 in clones vs selection-compressed
    in diverse runs.'
- run_id: run-cd41b08b
  role: run
  label: Mononoke 276-run Q-03 main sweep
- run_id: run-57a91733
  role: run
  label: Mononoke 192-run viable identical-clone follow-up
- run_id: run-5fd91488
  role: run
  label: SPEC-01 divergence figure render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q03_branching_rps.h5
  role: data
  label: Diverse-founder L=31 & L=40 sweep (276 runs)
- hdf5_path: runs/wave1_q01_q04/q03_monomorphic_followup.h5
  role: data
  label: Viable identical-clone L=24 & L=31 sweep (192 runs)
- file: scripts/explore/run_q03_monomorphic_followup.py
  role: script
  label: Viable identical-clone script
  anchor: _make_viable_monomorphic_ancestor
- file: evolutionary/member.py
  role: script
  label: Continuous 5x23 genome inheritance
  anchor: _clip_parameters
- doi: 10.1023/A:1006554906681
  role: citation
  label: Geritz et al. (1998) Evol. Ecol.
- doi: 10.1038/22521
  role: citation
  label: Dieckmann & Doebeli (1999) Nature
- doi: 10.1126/science.1101456
  role: citation
  label: Doebeli, Hauert & Killingback (2004) Science
conventions_sha256: null
curated_by: agent
cluster: Societies And Geography
created_at: '2026-12-31T18:32:03+00:00'
updated_at: '2026-12-31T21:26:54+00:00'
edges:
- target: A-02
  kind: assumes
  note: Uses gentle mutation and unlocked personality traits
- target: D-02
  kind: depends_on
  note: Tests spontaneous role splitting from clones
---

Seeding an island with identical open-border clones rules out spontaneous role splitting. Across nearly two hundred thriving worlds spanning four mutation speeds and three raid-loot rewards, continuous mating across open borders blends new mutations into one unshaped Trader cloud with virtually zero genetic separation across borders and isotropic variation in trait space.

By contrast, worlds seeded with diverse random founders preserve genuine multi-lineage family structure over hundreds of rounds: border-isolated groups stay genetically distinct and selection compresses variation along specific functional axes rather than drifting evenly in every direction.

### Technical details

- **Sweep scope (`run-cd41b08b` 276 runs + `run-57a91733` 192 runs on Mononoke, 450r):** `A-02` `modern` oases (`free_genome_bounds=True`, `learning_mode='none'`) across 4 `mutation_sigma` $\in \{0.04, 0.08, 0.16, 0.25\}$ × 3 `loot_efficiency` $\in \{0.00, 0.75, 1.50\}$. Initial low-clear clone (`clear` bias `0.20 < 1.0`) died `0/138` from turn-1 lockdown (`Q-01`); viable open-border clone (`clear` `0.70`, `reproduce` `0.65`) survived `192/192 (100%)` across $L \in \{24, 31\}$.
- **Identical clones vs diverse founders (strictly 450-round survivors):** Clones stay `98.8%–100.0%` Traders (`Raiders <= 1.1%`, `Hermits = 0%`) with negligible $F_{ST}$ (`0.000049` at $L=31$, `0.000096` at $L=24$), isotropic 115-D PCA participation ratio (`9.86/10` at $L=31$), and linear `gene_std` scaling (`0.020 -> 0.125`). Diverse founders (`51/120` at $L=31$, `13/18` at $L=40$) sustain `~2,000×` stronger $F_{ST}$ (`0.068–0.176` loot-pooled; up to `0.220` at $L=40, \text{loot}=0$) and selection-compressed PCA PR (`4.21–8.71`), with `K_gene = 2.0–3.5` loot-pooled (up to `3.7` at $L=40, \text{loot}=0$).
- **Opt-in switch & anchor:** `monomorphic_init=True` in `evolutionary/config.py` and `evolutionary/island.py:Island.__init__` (default `False`).
