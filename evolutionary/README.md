# Evolutionary Leviathan (Non-LLM Spatial Toy Model)

A fast, purely programmatic, non-LLM agent-based simulation for studying **evolutionary game theory**, **cultural propagation**, and **emergent global order** on a 2D toroidal grid.

It shares the common grid, member, population, and relationship-matrix substrate in [`shared/`](../shared/), completely parallel to the LLM-based Leviathan in [`llm/`](../llm/).

## How Decisions Work

Each agent (`Member`) carries a genome (`parameter_dict`): 5 continuous weight vectors (for `attack`, `offer`, `reproduce`, `clear`, and `offer_land`), each multiplying 21 normalized local & relational inputs:

- Self state: productivity, vitality, cargo, age, cleared neighbor count
- Target state: productivity, vitality, cargo, age, cleared neighbor count
- Relationship network overlaps: `victim_overlap`, `benefit_overlap`, `benefit_land_overlap`
- Pairwise normalized memories: passive/active victim, benefit, and land-gift histories
- Recent decayed interaction memories: `recent_help_received`, `recent_harm_received`

A decision triggers whenever the inner product exceeds the threshold:

```
score = dot(parameter_dict[action], inputs) > threshold
```

No LLM calls, API keys, or external servers are required.

### Evolution & Emergent Order Mechanisms

1. **Biological selection & mutation**: Qualified mutually cleared neighbors reproduce (`_bear`), producing offspring whose productivity and gene vectors inherit a mutated average of both parents.
2. **Cultural transmission & coalition coloring**: Gifting cargo (`_offer`) or land (`_offer_land`) slightly shifts the recipient's gene vector toward the giver (`parameter_influence`) and spreads the giver's coalition color (`_current_color`). Attacking a same-color agent resets the attacker's color.
3. **Emergent passage networks**: Agents recursively explore neighbors across tiles whose owners grant `clear` passage, creating endogenous trade/reproduction/conflict networks.
4. **Opt-in within-lifetime learning**: Pure evolutionary selection is the default (`enable_learning=False`). Pass `enable_learning=True` (or `--learning`) to enable reward-gradient updates and strategy-profile switching.

## Quick Start

### CLI

```bash
python -m evolutionary.cli --members 30 --land 15x15 --rounds 100 --seed 42
# or via the top-level script:
python scripts/run_evolutionary.py --members 30 --land 15x15 --rounds 100 --seed 42
```

### Python API

```python
from evolutionary import Engine, SimulationConfig, Analyzer

config = SimulationConfig(
    init_member_num=30,
    land_shape=(15, 15),
    rounds=100,
    random_seed=42,
    enable_learning=False,  # pure evolutionary selection
)
engine = Engine(config=config)
engine.run()

df = engine.to_dataframe()
analyzer = Analyzer(engine.island)
print(analyzer.color_clusters())
print(analyzer.gene_variance())
```
