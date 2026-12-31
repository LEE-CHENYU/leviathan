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
- **Reconsider when:** Using `color_visible=True`, tunable `color_adopt_prob`/`color_cooldown`/`color_inertia`, and `fresh_schism_color=True` (implemented in `A-01` / `SimulationConfig`, tested in `Q-02`).

```yaml backtrack
id: BT-001
title: Color-Blind Tribes (Team Colors Ignored by Default)
regime:
  enable_learning: false
  gene_input_dim: 21
  preset: classic
hypothesis: In pure evolution mode, colored clusters on the map mean creatures are
  cooperating based on team color.
reason_ruled_out: 'Creatures cannot see team color yet: _current_color is absent from
  all 21 inputs when enable_learning=False, any single gift overwrites 100% of color
  regardless of parameter_influence=0.01, and founder self-betrayal is a no-op reset.'
evidence_refs:
- evolutionary/member.py
- evolutionary/island.py
reconsider_when: Using color_visible=True, stabilized color adoption, and fresh_schism_color=True (implemented in A-01; Q-02).
created_at: '2026-12-30T18:10:12+00:00'
```

## [BT-002] Map-Size Distortion and Heavy Birth Scrambling

- **Ruled out:** Shared-history scores blow up on bigger maps (_overlap_of_relations L2 Hellinger sum scales as O(sqrt(N)) with an unparenthesized a + b + c + d / 4 bug), and every birth scrambles all 105 traits by U(-0.4, +0.4), washing out selection.
- **Reconsider when:** Using L1-normalized overlaps with parenthesized / 4, `tanh`-clipped neighbor counts, and `mutation_mode="sparse_gaussian"` (implemented in `A-01`).

```yaml backtrack
id: BT-002
title: Map-Size Distortion and Heavy Birth Scrambling
regime:
  decision_threshold: 1.0
  parameter_fluctuation: 0.4
  preset: classic
hypothesis: Current shared-history scoring and birth mutation work cleanly across
  small and large islands.
reason_ruled_out: Shared-history scores blow up on bigger maps (_overlap_of_relations
  L2 Hellinger sum scales as O(sqrt(N)) with an unparenthesized a + b + c + d / 4
  bug), and every birth scrambles all 105 traits by U(-0.4, +0.4), washing out selection.
evidence_refs:
- shared/island.py
- evolutionary/member.py
reconsider_when: Using L1-normalized overlaps, tanh-clipped neighbor counts, and sparse_gaussian mutation (implemented in A-01).
created_at: '2026-12-30T18:10:12+00:00'
```

## [BT-003] Rewardless, Cost-Free Raiding and Missed Conquest

- **Ruled out:** Attacking destroys the victim's food without giving loot to the attacker, costs zero energy or retaliation risk, and checks a stale empty-tile list on kill so full maps yield zero immediate land capture (_attack in evolutionary/island.py).
- **Reconsider when:** Using `SimulationConfig` payoff levers `loot_efficiency`, `immediate_conquest`, `attack_cost`, `retaliation_rate`, and `trade_synergy` (implemented in `A-01`, tested in `Q-05`).

```yaml backtrack
id: BT-003
title: Rewardless, Cost-Free Raiding and Missed Conquest
regime:
  combat_cost: 0.0
  loot_efficiency: 0.0
  preset: classic
hypothesis: Current attacks work like real resource raids and territorial conquest.
reason_ruled_out: Attacking destroys the victim's food without giving loot to the
  attacker, costs zero energy or retaliation risk, and checks a stale empty-tile list
  on kill so full maps yield zero immediate land capture (_attack in evolutionary/island.py).
evidence_refs:
- evolutionary/island.py
reconsider_when: Using SimulationConfig payoff levers loot_efficiency, immediate_conquest, attack_cost, retaliation_rate, and trade_synergy (implemented in A-01; Q-05).
created_at: '2026-12-30T18:10:12+00:00'
```

## [BT-004] Small Default Presets (15x15–24x24) as Long-Horizon Baselines

- **Ruled out:** Running current 15x15 or 24x24 presets (`attack_cost=2.0`, `consume`-before-`recover`, random `U(-500, 1000)` founder relations) as multi-hundred-round experimental baselines yields 75%–100% extinction within ~60–100 rounds (only 11.4% survival across 140 preset runs, F-01), while surviving seeds collapse into dense pacifist single-color monocultures (F-03).
- **Reconsider when:** Combat-before-upkeep lethality and founder nucleation/seeding bottlenecks are fixed, or sweeps run at $L \ge 32$ ($N_0 \ge 64$) after fixing the overlap-cache rebuild wall (F-06).

```yaml backtrack
id: BT-004
title: Small Default Presets (15x15-24x24) as Long-Horizon Baselines
regime:
  grid_size:
    max: 24
  attack_cost:
    max: 2.0
  preset: default | modern | silk_road | tribal_wars | mountain_divide | classic
hypothesis: Current 15x15 and 24x24 presets sustain diverse multi-tribe populations over 250+ rounds.
reason_ruled_out: 88.6% of 140 preset runs (20 seeds x 7 configs) go extinct within 62-96 rounds due to combat-before-upkeep deaths and finite-size mating nucleation; surviving runs collapse to near-pacifist monoculture (dominant_color_share 0.89-1.00).
evidence_refs:
- runs/foundational/stage1_presets.h5#/results/survived
- runs/foundational/stage2_threshold.h5#/results/survived
- runs/foundational/stage6_scaling.h5#/results/survived
reconsider_when: Combat-before-upkeep and early founder bottlenecks are resolved, or sweeps run at L >= 32 after fixing overlap-cache thrashing (F-01, F-03, F-06).
created_at: '2026-12-31T00:15:00+00:00'
```

## [BT-005] Uncleaned Learning Modes for Baldwin-vs-Selection Science (Q-04)

- **Ruled out:** Running current `learning_mode="baldwin"` or `"lamarckian"` to test Baldwin genetic assimilation vs pure selection (`Q-04`) is confounded by two implementation bugs: colonization (`_expand`, `immediate_conquest`) is logged under `round_action_dict["clear"]`, driving `learned_params["clear"]` 5× more negative than other actions and collapsing Lamarckian survival to 8%, while hardcoded `_STRATEGY_PROFILES` / `_target_scale` / `_update_adaptive_scales` multipliers shift round-1 behavior by +26% before a single gradient update occurs (F-05).
- **Reconsider when:** Colonization is separated from `clear` reward updates and pure gradient learning is cleanly decoupled from hardcoded strategy heuristics.

```yaml backtrack
id: BT-005
title: Uncleaned Learning Modes for Baldwin-vs-Selection Science
regime:
  learning_mode: baldwin | lamarckian
hypothesis: Current learning_mode cleanly isolates within-lifetime reward-gradient learning from pure selection.
reason_ruled_out: Colonization events record under round_action_dict['clear'] and trigger repeated negative reward updates (clear learned L2 norm -0.49 Baldwin, -0.58 Lamarckian, crashing Lamarckian survival to 8%), and hardcoded heuristics alter round-1 benefit_rate by +26% at zero gradient steps.
evidence_refs:
- runs/foundational/stage5_evolution.h5#/results/end_learned
- runs/foundational/verify_large_and_heuristics.h5
reconsider_when: Colonization is decoupled from clear learning updates and hardcoded profile/target scaling is separated into an explicit switch (F-05, Q-04).
created_at: '2026-12-31T00:15:00+00:00'
```

## [BT-006] Pre-Fix V1 Default Initial Conditions and Engine Artifacts (Superseded by A-02)

- **Ruled out:** Running the pre-fix v1 default combination (`init_relation_mode="legacy_random"` with $U(-500, 1000)$ founder memories, `init_demographics_mode="legacy_wide"` spanning ages 10–99, `recover_before_upkeep=False`, Euclidean RGB `color_similarity_mode="legacy_rgb"`, majority-biased `birth_color_mode="majority_parent"`, `_expand` logged under `"clear"`, coupled learning heuristics, and per-birth/death full overlap-cache wipes) as our active research baseline produces severe demographic, color, learning, and compute artifacts (`F-01`–`F-06`).
- **Reconsider when:** Explicitly invoking the `classic` preset or individual legacy config switches (`init_relation_mode="legacy_random"`, `recover_before_upkeep=False`, `color_similarity_mode="legacy_rgb"`, `birth_color_mode="majority_parent"`, `learning_heuristics=True`) for controlled backward-compatibility ablations against `A-02`.

```yaml backtrack
id: BT-006
title: Pre-Fix V1 Default Initial Conditions and Engine Artifacts
regime:
  engine_version: v1_pre_fix
  init_relation_mode: legacy_random
  init_demographics_mode: legacy_wide
  recover_before_upkeep: false
  color_similarity_mode: legacy_rgb
  birth_color_mode: majority_parent
hypothesis: Pre-fix v1 defaults provide a clean baseline for studying open borders, team colors, evolution, and lifetime learning.
reason_ruled_out: Pre-fix v1 defaults combine 88.6% preset extinction from combat-before-upkeep lethality (F-01), a 35x founder-to-offspring memory cliff (F-02), an 82% majority-team birth ratchet plus 0.453 stranger RGB similarity (F-03), expand-to-clear learning collapse and +26% round-1 heuristic bias (F-05), and 1.2-1.6 FPS overlap-cache rebuild stalls on 40x40 maps (F-06).
evidence_refs:
- runs/foundational/stage1_presets.h5
- runs/foundational/stage4_colors.h5
- runs/foundational/stage5_evolution.h5
- runs/foundational/stage6_scaling.h5
reconsider_when: Running controlled legacy ablations via SimulationConfig.preset('classic') or explicit v1 switches against the v2 baseline (A-02).
created_at: '2026-12-31T02:45:00+00:00'
```

## [BT-007] Intermediate Horizontal Gene Blending Under Symmetric Free Genome Bounds

- **Ruled out:** Sweeping linear gift-driven gene blending (`parameter_influence` $\alpha \in [0.03, 0.60]$) with unconstrained zero-mean `free_genome_bounds=True` (`[-1, 1]^{115}`) contracts every resident's gene-vector L2 norm toward zero (`5.69` at $\alpha = 0$ down to `1.47` at $\alpha = 0.30$ by round 30), silencing decisions below `decision_threshold = 1.0` and causing `98.75%` pooled extinction (`79/80` runs across $\alpha \in \{0.03, 0.08, 0.15, 0.30, 0.60\}$ on $32 \times 32$ oases: `0/16` survival at `{0.03, 0.15, 0.30, 0.60}` and `1/16 = 6.25%` at `0.08`, vs `6/16 = 37.5%` at $\alpha = 0$). Exact cloning at $\alpha = 1.0$ restores gene L2 norm (`6.18` early, `6.39` late) without restoring 300-round survival (`1/16 = 6.25%`).
- **Reconsider when:** Using biologically sign-locked bounds (`free_genome_bounds=False`, which preserves nonzero decision drive and $35.4\%$–$51.0\%$ survival across $\alpha \in [0, 1]$), or implementing norm-preserving spherical interpolation for `parameter_absorb`.

```yaml backtrack
id: BT-007
title: Intermediate Horizontal Gene Blending Under Symmetric Free Genome Bounds
regime:
  free_genome_bounds: true
  parameter_influence:
    min: 0.03
    max: 0.6
  decision_threshold: 1.0
hypothesis: Sweeping linear gift-driven gene blending across alpha in [0, 1] under unconstrained [-1, 1] genome bounds cleanly maps consensus versus fragmentation.
reason_ruled_out: Repeated convex averaging of zero-mean [-1, 1] gene vectors shrinks L2 norm 3.9x by round 30 (5.69 -> 1.47 at alpha=0.30), pushing inner products below decision_threshold=1.0 and causing 98.75% pooled extinction across alpha in [0.03, 0.60] (0/16 survival at 0.03, 0.15, 0.30, 0.60; 1/16 at 0.08 vs 6/16 at alpha=0). Exact cloning at alpha=1.0 restores gene norm (6.18) though survival stays low (1/16).
evidence_refs:
- runs/wave1_q01_q04/q02_chromodynamics.h5#/results/s2a_fb_survived
- runs/wave1_q01_q04/q02_chromodynamics.h5#/results/s2a_fb_early_gene_l2
reconsider_when: Using free_genome_bounds=False (sign-locked bounds) or norm-preserving spherical gene blending in parameter_absorb.
created_at: '2026-12-31T10:08:00+00:00'
```



## [BT-008] A closed border also prevented births

Older islands required permission even for two willing parents who lived next door. Closing every border prevented every birth, so everyone eventually died of old age or earlier. The older survival curve still describes those rules. Its closed endpoint alone cannot tell us whether families need long-distance travel or outside help. The new controls change only the mating rule within the minimal preset.

```yaml backtrack
id: BT-008
title: A closed border also prevented births
regime:
  static_clear_prob: 0.0
  adjacent_reproduction: false
hypothesis: Extinction when travel is banned establishes that distant contacts are essential for survival.
reason_ruled_out: The permit requirement removes all potential parents when every gate is closed. Finite lifetimes then force extinction independently of food supply and raids.
evidence_refs:
- evolutionary/island.py
- tests/test_minimal.py
- lemmata/claims/PERC-01.md
- lemmata/claims/MIN-01.md
- runs/minimal/baseline.h5#/results/births
reconsider_when: Direct neighbors can reproduce regardless of travel permission and the study controls access to more distant contacts.
created_at: '2026-12-31T21:47:00+00:00'
```
