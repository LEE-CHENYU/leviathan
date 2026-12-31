---
id: LRN-01
kind: numeric
title: Short-sighted learning sinks islands while parent-credit rescues
status: accepted
summary: On 31x31 unconstrained islands, one-round self-reward collapses fast learners
  to 0% survival, while parent-credit (alone or with traces) lifts survival 2.8x–13x.
regime:
  bounds: free_genome_bounds=True
  engine: v2_post_fix
  grid_size: 31x31
  premise: A-02
  reward_modes: myopic | kin_inclusive | multi_round
artifacts:
- file: runs/wave1_q01_q04/figures/fig_lrn01_horizon_survival.png
  role: figure
  label: '350-round island survival (% of 10 paired runs/point) versus within-lifetime
    learning speed η (31×31 oasis maps, α = 0, unconstrained genes). Dotted baseline
    marks pure evolution without learning (40%, 4/10). Short-sighted single-round
    self-reward (red curves: 6/50 reset at birth, 2/50 inherited) hits 0/40 survival
    in the shaded fast-learning collapse zone (η ≥ 0.12) while raising Baldwin raiding
    (1.11 vs 0.69–0.73 raids/resident, n = 10, p ≤ 0.020). Parent-credit (Hamilton
    r = 0.5) alone or paired with λ = 0.65 multi-round traces lifts per-curve survival
    to 40%–52% (n = 50 pairs each, McNemar p ≤ 4.1e-5; mode-pooled n = 100: p ≤ 4.2e-10),
    except fast reset-at-birth trace overshoot (10% at η = 0.25).'
- run_id: run-335185af
  role: run
  label: Haku 832-run Q-04 sweep (Stages 4A & 4B)
- run_id: run-bf20b655
  role: run
  label: Haku 70-run paired action-rate diagnostic
- run_id: run-beab7a29
  role: run
  label: LRN-01 survival boundary figure render (--plot-only)
- hdf5_path: runs/wave1_q01_q04/q04_learning_vs_greed.h5
  role: data
  label: Stages 4A & 4B survival and learned weight shifts
- hdf5_path: runs/wave1_q01_q04/q04_action_rates.h5
  role: data
  label: Rounds 15-120 offer/attack/raid_to_gift rates
- file: scripts/explore/run_q04_action_check.py
  role: script
  label: Paired action-rate diagnostic script
- file: evolutionary/island.py
  role: script
  label: Parent-credit and eligibility-trace reward hook
  anchor: new_round
- doi: 10.1073/pnas.092080099
  role: citation
  label: Macy & Flache (2002) PNAS
- arxiv_id: '1702.03037'
  role: citation
  label: Leibo et al. (2017) Sequential Social Dilemmas
conventions_sha256: null
curated_by: agent
cluster: Societies And Geography
created_at: '2026-12-31T18:32:03+00:00'
updated_at: '2026-12-31T18:41:42+00:00'
edges:
- target: A-02
  kind: assumes
  note: Uses pure reward-gradient learning without heuristics
- target: F-11
  kind: depends_on
  note: Extends F-11 myopic trap across reward horizons
---

Whether lifetime learning helps or hurts depends primarily on **how far ahead the reward looks**, not whether habits reset at birth or pass to children. Under one-round self-reward, bearing a child or giving food immediately drains the actor's own balance, so trial-and-error pushes learned childbirth and sharing weights negative while leaving raiding unpunished—and faster learning guarantees extinction.

Crediting parents for their newborn's starting health, supplies, and land—either alone or paired with multi-round memory traces—reverses that trap: learned childbirth weights flip positive, Baldwin raiding drops sharply, and survival climbs severalfold (with one boundary caveat: adding multi-round traces overshoots at the highest learning speed when habits reset at birth).

### Technical details

- **Sweep scope (`run-335185af` Stages 4A & 4B = 580 runs + `run-bf20b655` 70-run action check on Haku, `31 × 31`, `free_genome_bounds=True`, `learning_heuristics=False`):** `kin_inclusive` adds Hamilton $r = 0.5$ newborn start-state credit; `multi_round` combines that same parent-credit **plus** $\lambda = 0.65$ eligibility traces (`evolutionary/island.py:new_round`).
- **Paired survival phase boundary:** In Stage 4A ($\alpha \in [0, 0.08]$, $n = 40$/mode), myopic survival falls (`12.5%` Baldwin, `10.0%` Lamarckian vs `30.0%` `none`), while parent-credit and parent+trace lift survival `2.8×–4.0×` (`35.0%–40.0%`, mode-pooled $n = 80$ McNemar $p \le 5.8 \times 10^{-6}$). In Stage 4B ($\alpha = 0$, $\eta \in [0.005, 0.25]$, $n = 50$/curve), fast myopic learners hit **`0/40 (0%)`** for $\eta \ge 0.12$, whereas parent-credit and parent+trace lift per-curve survival `4.0×–13.0×` (`40%–52%`, $p \le 4.1 \times 10^{-5}$; mode-pooled $n = 100$: `46%` and `50%` vs `8%`, $p = 4.1 \times 10^{-10}$ and $3.1 \times 10^{-11}$).
- **Mechanism & logging caveats:** In `q04_learning_vs_greed.h5`, `trade_per_cap`/`raid_per_cap`/`birth_per_cap`/`raid_to_gift` are `0.0` due to post-step `round_action_dict` clearing; in `q04_action_rates.h5`, `repro_per_cap`/`clear_per_cap` are `0.0` because `member.last_round_actions` logs only `expand`/`attack`/`offer`/`offer_land`. Reproduction suppression is therefore evidenced via adult `plasticity_repro` (`-0.007` to `-0.016` myopic vs `+0.004` to `+0.011` parent-credit/trace) and collapsed round-120 `end_pop` (`10.9–11.1` vs `71.0–144.5`), while `q04_action_rates.h5` confirms elevated raiding (`baldwin/myopic` `1.113` vs `0.686–0.727`, $n = 10$ Wilcoxon $p \le 0.0195$; mode-pooled $n = 20$: `1.027` vs `0.688–0.729`, $p \le 0.0172$).
