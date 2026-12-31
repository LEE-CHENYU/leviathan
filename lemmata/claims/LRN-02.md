---
id: LRN-02
kind: numeric
title: Parent-credit learning turns helpful habits into born-in instincts
status: draft
summary: Even when learned habits reset at birth, parent-credit learning shrinks adult
  adjustment over generations while born-in cooperation rises—confirming Baldwin assimilation.
regime:
  alpha: 0.00 (assimilation), 0.08 (BT-007 rescue)
  engine: v2_post_fix
  grid_size: 31x31
  premise: A-02
  rounds: '350'
artifacts:
- file: runs/wave1_q01_q04/figures/fig_lrn02_baldwin_assimilation.png
  role: figure
  label: 'Early (rounds 50–100) versus late (rounds 250–350) paired comparisons across
    strictly 350-round surviving 31×31 oasis runs (α = 0 Stage 4B learners plus Stage
    4A no-learning control pooled across α ∈ {0, 0.01, 0.03, 0.08}, n = 12; mean ±
    SE, two-sided Wilcoxon p). Top: adult habit adjustment norm ||g_adult − g_birth||
    drops 54%–74% across all parent-credit and trace learners (p ≤ 2e-6). Bottom:
    born-in cooperation score in innate genes rises significantly in both reset-at-birth
    Baldwin modes (p = 0.044, 0.029) and inherited parent+trace (p = 0.005) while
    staying flat under pure selection (p = 0.68; α = 0 alone n = 4, p = 0.88).'
- run_id: run-335185af
  role: run
  label: Haku 832-run Q-04 sweep (Stages 4A & 4B)
- run_id: run-7794328e
  role: run
  label: LRN-02 Baldwin assimilation figure render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q04_learning_vs_greed.h5
  role: data
  label: Early/late plasticity, innate cooperation & Price channels
- file: scripts/explore/run_q04_learning_vs_greed.py
  role: script
  label: Baldwin assimilation & Price decomposition
  anchor: _step_with_price_decomp
- file: evolutionary/member.py
  role: script
  label: Innate vs learned parameter separation
  anchor: enable_learning
- doi: 10.1016/j.biosystems.2004.04.002
  role: citation
  label: Suzuki & Arita (2004) BioSystems
conventions_sha256: null
curated_by: agent
cluster: Societies And Geography
created_at: '2026-12-31T18:32:03+00:00'
updated_at: '2026-12-31T20:06:20+00:00'
edges:
- target: A-02
  kind: assumes
  note: Enforces strict innate-only inheritance under Baldwin mode
- target: LRN-01
  kind: depends_on
  note: Tracks genetic assimilation across rescued learner lineages
---

Rescuing survival is only half the story: well-aligned lifetime learning also accelerates slow genetic evolution. Across surviving islands without gift persuasion, adults in later generations need less than half as much lifetime adjustment as early generations—even when every newborn starts with its learned slate wiped clean—because natural selection steadily encodes the cooperative habit into born-in genes.

Direct inheritance of learned habits speeds that encoding even further and flips the learning term of the three-channel Price decomposition from negative to positive. As an extra surprise, parent-credit learning also rescues unconstrained islands from the blending collapse seen without learning (`BT-007`), restoring survival when pure selection dies out completely.

### Technical details

- **Baldwin genetic assimilation (`run-335185af`, Stage 4B strictly 350-round survivors at $\alpha = 0$):** Comparing rounds 50–100 against rounds 250–350 per surviving run (two-sided Wilcoxon): in `baldwin/kin_inclusive` (`n = 26`), adult plasticity $\|\mathbf{g}_{\text{adult}} - \mathbf{g}_{\text{birth}}\|$ drops `54.0%` (`0.531 -> 0.244`, $p = 2.98 \times 10^{-8}$) while `innate_coop_score` rises (`+0.016 -> +0.086`, $p = 0.0435$); in `baldwin/multi_round` (`n = 24`), plasticity drops `68.7%` (`0.474 -> 0.148`, $p = 2.38 \times 10^{-7}$) while innate cooperation doubles (`+0.117 -> +0.231`, $p = 0.0291$). Direct inheritance (`lamarckian/multi_round`, `n = 26`) drops plasticity `74.3%` ($p = 2.98 \times 10^{-8}$) with `+0.150` innate gain ($p = 0.0051$), whereas pure selection (`none` from Stage 4A pooled across $\alpha \in \{0, 0.01, 0.03, 0.08\}$, `n = 12`, $p = 0.677$; $\alpha = 0$ alone: `n = 4`, $p = 0.875$) stays flat.
- **Three-channel Price decomposition & `BT-007` rescue:** Vertical selection `P_vert` stays positive across Stage 4B survivor groups (`+0.00011` to `+0.00115`), while `P_learn` flips from negative under myopic reward (`-0.00068` Baldwin `n = 6`, `-0.00024` Lamarckian `n = 2`) to positive under parent-credit/trace (`+0.00008` to `+0.00056`). At $\alpha = 0.08$ in Stage 4A, pure selection goes `0/10` extinct (`BT-007`), whereas parent-credit/trace learners rescue `15/40 (37.5%)` (Fisher $p = 0.022$).
