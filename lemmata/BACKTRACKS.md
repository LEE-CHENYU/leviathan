# Negative Results & Ruled-Out Regimes (`BACKTRACKS.md`)

Surfaced automatically before new parameter sweeps so agents and researchers do not repeat dead ends.

<!--
Example entry structure (copy, uncomment the fenced block, and fill in real evidence):

## [BT-001] Under-Resolved Grid at Strong Coupling

- **Ruled out:** Discretization size `N_grid < 64` produces relative observable errors > 1e-2 when `coupling > 2.0`.
- **Reconsider when:** Using adaptive refinement or `N_grid >= 128` verified with a multi-resolution convergence ladder.

# ```yaml backtrack
# id: BT-001
# title: Under-Resolved Grid at Strong Coupling
# regime:
#   coupling:
#     min: 2.0
#   N_grid:
#     max: 64
# hypothesis: "N_grid = 48 suffices across the full parameter sweep."
# reason_ruled_out: "Observables fail to converge within 1e-3 relative tolerance at strong coupling."
# evidence_refs:
#   - "runs/run_0012.h5#/results/observable"
# reconsider_when: "N_grid >= 128 verified via check_convergence_ladder"
# ```
-->
## [BT-001] Color-Blind Tribes (Team Colors Ignored by Default)

- **Ruled out:** Creatures cannot see team color yet: _current_color is absent from all 21 inputs when enable_learning=False, any single gift overwrites 100% of color regardless of parameter_influence=0.01, and founder self-betrayal is a no-op reset.
- **Reconsider when:** A visible same_color input, tunable color_adopt_prob, and fresh traitor color for founders are added (A-03, Q-02).

```yaml backtrack
id: BT-001
title: Color-Blind Tribes (Team Colors Ignored by Default)
regime:
  enable_learning: false
  gene_input_dim: 21
hypothesis: In pure evolution mode, colored clusters on the map mean creatures are
  cooperating based on team color.
reason_ruled_out: 'Creatures cannot see team color yet: _current_color is absent from
  all 21 inputs when enable_learning=False, any single gift overwrites 100% of color
  regardless of parameter_influence=0.01, and founder self-betrayal is a no-op reset.'
evidence_refs:
- evolutionary/member.py
- evolutionary/island.py
reconsider_when: A visible same_color input, tunable color_adopt_prob, and fresh traitor
  color for founders are added (A-03, Q-02).
created_at: '2026-12-30T18:10:12+00:00'
```

## [BT-002] Map-Size Distortion and Heavy Birth Scrambling

- **Ruled out:** Shared-history scores blow up on bigger maps (_overlap_of_relations L2 Hellinger sum scales as O(sqrt(N)) with an unparenthesized a + b + c + d / 4 bug), and every birth scrambles all 105 traits by U(-0.4, +0.4), washing out selection.
- **Reconsider when:** Overlaps are L1-normalized with parenthesized / 4, neighbor counts are clipped, and mutation uses gentle per-trait Gaussian steps (A-03).

```yaml backtrack
id: BT-002
title: Map-Size Distortion and Heavy Birth Scrambling
regime:
  decision_threshold: 1.0
  parameter_fluctuation: 0.4
hypothesis: Current shared-history scoring and birth mutation work cleanly across
  small and large islands.
reason_ruled_out: Shared-history scores blow up on bigger maps (_overlap_of_relations
  L2 Hellinger sum scales as O(sqrt(N)) with an unparenthesized a + b + c + d / 4
  bug), and every birth scrambles all 105 traits by U(-0.4, +0.4), washing out selection.
evidence_refs:
- shared/island.py
- evolutionary/member.py
reconsider_when: Overlaps are L1-normalized with parenthesized / 4, neighbor counts
  are clipped, and mutation uses gentle per-trait Gaussian steps (A-03).
created_at: '2026-12-30T18:10:12+00:00'
```

## [BT-003] Rewardless, Cost-Free Raiding and Missed Conquest

- **Ruled out:** Attacking destroys the victim's food without giving loot to the attacker, costs zero energy or retaliation risk, and checks a stale empty-tile list on kill so full maps yield zero immediate land capture (_attack in evolutionary/island.py).
- **Reconsider when:** SimulationConfig adds tunable loot_efficiency, immediate_conquest, attack_cost, retaliation, and trade_synergy (A-03, Q-05).

```yaml backtrack
id: BT-003
title: Rewardless, Cost-Free Raiding and Missed Conquest
regime:
  combat_cost: 0.0
  loot_efficiency: 0.0
hypothesis: Current attacks work like real resource raids and territorial conquest.
reason_ruled_out: Attacking destroys the victim's food without giving loot to the
  attacker, costs zero energy or retaliation risk, and checks a stale empty-tile list
  on kill so full maps yield zero immediate land capture (_attack in evolutionary/island.py).
evidence_refs:
- evolutionary/island.py
reconsider_when: SimulationConfig adds tunable loot_efficiency, immediate_conquest,
  attack_cost, retaliation, and trade_synergy (A-03, Q-05).
created_at: '2026-12-30T18:10:12+00:00'
```

