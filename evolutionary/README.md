# Evolutionary Leviathan (Non-LLM Spatial Toy Model)

A fast, purely programmatic, non-LLM agent-based simulation for studying **evolutionary game theory**, **cultural propagation**, and **emergent global order** on a 2D toroidal grid.

It shares the common grid, member, population, and relationship-matrix substrate in [`shared/`](../shared/), completely parallel to the LLM-based Leviathan in [`llm/`](../llm/).

## How Decisions Work

Each agent (`Member`) carries five inherited weight vectors (`parameter_dict`), one each for `attack`, `offer`, `reproduce`, `clear`, and `offer_land`. The CLI and Playable Sandbox start with the `minimal` preset. Fifteen inputs drive each decision.

- Productivity, vitality, cargo, and age of the acting creature and its target
- The pair's accumulated history of raids, food gifts, and land gifts, tracked in each direction
- A constant input that lets each action evolve a baseline tendency

The preset uses 15 of the 23 stored positions per action. The remaining weights stay in the genome for compatibility. The analyzer and sandbox exclude them from behavioral summaries.

A score above the threshold triggers the decision.

```
score = dot(parameter_dict[action], inputs) > threshold
```

No LLM calls, API keys, or external servers are required.

### Evolution & Emergent Order Mechanisms

In Minimal Island, creatures whose territories touch can reproduce across a closed border when both choose to do so and can afford the costs. Offspring inherit traits from both parents and the map color of one. Creatures can grant `clear` passage, which opens routes for interactions across multiple territories. Gifts transfer existing food and harvests follow the map's fertility.

Other presets retain their established rules, including the use of additional inputs such as neighbor counts, shared connections, recent help or harm, and color where enabled. Choose `--preset modern` for the Modern Balanced model with seasonal harvests, gift-based persuasion, trade bonuses, and team colors. Within-lifetime learning remains opt-in with `--learning` or `--learning-mode`.

## Quick Start

### CLI

```bash
python -m evolutionary.cli --members 30 --land 15x15 --rounds 100 --seed 42
# or via the top-level script:
python scripts/run_evolutionary.py --members 30 --land 15x15 --rounds 100 --seed 42
```

For the Playable Sandbox, run `python scripts/run_sandbox.py --paused` and open `http://127.0.0.1:8050/`. Switch models through **World Preset** or pass `--preset` when launching the server.

### Python API

```python
from evolutionary import Engine, SimulationConfig, Analyzer

config = SimulationConfig.preset(
    "minimal",
    init_member_num=30,
    land_shape=(15, 15),
    rounds=100,
    random_seed=42,
)
engine = Engine(config=config)
engine.run()

df = engine.to_dataframe()
analyzer = Analyzer(engine.island)
print(analyzer.color_clusters())
print(analyzer.gene_variance())
```

`SimulationConfig()` keeps the programmatic defaults used by existing scripts.

For every preset, parental food and land endowments now carry `phase="reproduce"` in the event stream. Count voluntary gifts using `offer` events with `phase="trade"` and `offer_land` events with `phase="land"`. The aggregate benefit totals still include transfers to newborns.

### Reproducing the passage study

The [minimal island lens](../lemmata/lenses/minimal-island.yaml) connects the rules, the closed-border control and the shuffled-permission comparison. All study scripts run from the repository root. They require `h5py` and `scipy` in addition to the main dependencies. The commands below use the Lemmata CLI for tracking. A clean checkout can regenerate the local data with the following commands.

```bash
lemmata track --study "Families and passage on the minimal island" --claim MIN-01,MIN-02 -- .venv/bin/python scripts/explore/run_minimal.py --name baseline
lemmata track --study "Families and passage on the minimal island" --claim MIN-01,MIN-02 -- .venv/bin/python scripts/explore/run_minimal.py --name baseline --plot-only
```

Each starting island runs under eight settings. Two mating rules crossed with three fixed passage probabilities provide six controls. In the other two settings owners choose who may travel, with an optional shuffle among immediate neighbors. That shuffle preserves each owner's local grant count at its current state. It can change who ultimately reaches a destination. Newborn endowments are counted separately and pairs continue playing until the last resident dies or 300 rounds pass.

To reproduce the larger maps locally, use `scripts/explore/replicate_minimal.py --local --host Haku --workers 4` and repeat with `--host Mononoke` for the other seed block. Run `scripts/explore/plot_minimal.py` with the same Python interpreter once both blocks are complete. To analyze early raids and voluntary gifts, run `scripts/explore/early_minimal.py --plot-only` with the local baseline data. Each simulation script protects existing HDF5 output from accidental replacement.

For the temporary raid limit in [MIN-05](../lemmata/claims/MIN-05.md), generate the baseline first. The control script replays the first 20 rounds and checks both passage settings against it. The restriction applies only in this experiment.

```bash
lemmata track --study "Families and passage on the minimal island" --claim MIN-05 -- .venv/bin/python scripts/explore/early_raid_control.py
lemmata track --study "Families and passage on the minimal island" --claim MIN-05 -- .venv/bin/python scripts/explore/early_raid_control.py --plot-only
```
