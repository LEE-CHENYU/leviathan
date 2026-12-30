# Leviathan

Investigating how individual decisions, spatial interactions, and cultural/institutional dynamics converge into emergent social order in the spirit of Hobbesian *Leviathan*.

This repository hosts **two parallel Leviathan platforms** built on top of a **shared simulation core**:

| Package | Role | Decision Engine | Best For |
|---------|------|-----------------|----------|
| [`shared/`](shared/) | Common simulation substrate | — | Shared 2D toroidal `Land`, `MemberBase` / `IslandMemberBase`, `IslandBase` / `GridIslandBase`, relationship matrices, Gini metrics, persistence |
| [`evolutionary/`](evolutionary/) | **Evolutionary Leviathan** (non-LLM) | Pure programmatic inner-product gene vectors (`score = dot(genes, inputs) > threshold`) | Fast, deterministic evolutionary game theory sweeps, cultural transmission, coalition consolidation, emergent global order |
| [`llm/`](llm/) | **LLM Leviathan** (`MetaIsland` + `WorldKernel` + API) | Sandboxed Python code & mass-conserving standing laws written by external/local LLM agents | Open-ended strategic reasoning, institutional governance (canary + voting), live HTTP/SSE multi-agent world |

---

## Repository Layout

```
leviathan/
├── shared/          # Shared simulation substrate (MemberBase, IslandBase, GridIslandBase, Land, metrics, save, name_list)
├── evolutionary/    # Non-LLM programmatic spatial Leviathan (island, member, land, engine, analyzer, cli)
├── llm/             # LLM-based governed Leviathan
│   ├── MetaIsland/  #   LLM orchestrator, DAG nodes, prompts, contracts, physics, judge, strategic island
│   ├── kernel/      #   WorldKernel, CanaryRunner, Layer-0 conservation, Constitution, Oracle, SubprocessSandbox, Store
│   ├── api/         #   FastAPI server (/v1/world, /v1/agents, /v1/admin, discovery)
│   ├── static/      #   Live observer dashboard (dashboard.html) & onboarding page (index.html)
│   ├── config/      #   Model routing (models.yaml) & research loop config
│   └── utils/       #   LLM evaluation metrics & error classification
├── scripts/         # Runnable entrypoints (run_evolutionary.py, run_server.py, agents/, smoke tests)
├── tests/           # Pytest suite covering shared/, evolutionary/, and llm/
├── docs/            # Game mechanics, persona guides, architecture & design docs
├── notebooks/       # Historical analysis notebooks
├── research/        # Literature notes
└── archive/         # Archived legacy experiments
```

---

## 1. Evolutionary Leviathan (Non-LLM)

No API keys, LLM calls, or servers needed. Each agent carries 5 continuous gene vectors (`attack`, `offer`, `reproduce`, `clear`, `offer_land`) over 21 normalized self/target/relationship features. Genes evolve via reproduction with mutation and cultural absorption on gifts/land offers, while coalition colors track emergent group formation.

### CLI Quick Start

```bash
# Pure evolutionary selection (default)
python scripts/run_evolutionary.py --members 30 --land 15x15 --rounds 100 --seed 42

# Or via module entrypoint
python -m evolutionary.cli --members 30 --land 15x15 --rounds 100 --seed 42

# Opt-in within-lifetime adaptive learning + strategy profiles
python -m evolutionary.cli --members 30 --land 15x15 --rounds 100 --seed 42 --learning
```

### Python Quick Start

```python
from evolutionary import Engine, SimulationConfig, Analyzer

config = SimulationConfig(
    init_member_num=30,
    land_shape=(15, 15),
    rounds=100,
    random_seed=42,
    enable_learning=False,
)
engine = Engine(config=config)
engine.run()

df = engine.to_dataframe()
analyzer = Analyzer(engine.island)
print(analyzer.color_clusters())
print(analyzer.gene_variance())
```

See [`evolutionary/README.md`](evolutionary/README.md) for full details.

---

## 2. LLM Leviathan (MetaIsland + WorldKernel + API)

A persistent, deterministic multi-agent world with Layer-0 mass/energy conservation, canary-tested governance, Ed25519 signed receipts, and a live observer dashboard.

### Local Server Quick Start

```bash
# Start local API + live dashboard at http://localhost:8000/
python scripts/run_server.py --pace 5 --members 10

# Run local Ollama agents against the server
python scripts/agents/ollama_arena.py --base http://localhost:8000
```

See [`llm/README.md`](llm/README.md) and [`AGENTS.md`](AGENTS.md) for external agent integration, personas, and deployment (`Dockerfile`, `fly.toml`, `railway.json`).

---

## Installation & Testing

```bash
pip install -r requirements.txt
pip install -e .

# Run the entire test suite (shared + evolutionary + llm)
python -m pytest
```

## License

MIT License. See [`LICENSE`](LICENSE).
