# Leviathan — Claude Code Project Guide

## What This Project Is

Leviathan is an agent-based social evolution framework exploring how individual decisions converge into complex social systems (Hobbesian Leviathan). It cleanly separates **two parallel Leviathans** sharing a common simulation core:

1. **Evolutionary Leviathan (`evolutionary/`)** — fast, non-LLM programmatic spatial simulation using linear inner-product gene vectors, reproduction/mutation, cultural propagation, and coalition coloring for evolutionary game theory research.
2. **LLM Leviathan (`llm/`)** — distributed, externally discoverable, governed multi-agent world (`MetaIsland` + `WorldKernel` + FastAPI server + live observer dashboard) deployed via `Dockerfile` / `fly.toml`.

## Repository Layout

```
shared/                  # Shared simulation substrate (both Leviathans)
  member.py              # MemberBase & IslandMemberBase (identity, land, stats, interaction memory)
  land.py                # 2D toroidal Land (distance, borders, neighbor graph traversal, plotting)
  island.py              # IslandBase & GridIslandBase (population, relationship matrices, persistence)
  metrics.py             # Shared compute_gini
  save.py                # Persistence utilities (path_decorator, datetime_dir, dill)
  settings.py            # name_list loader
  name_list.txt          # Single copy of member names

evolutionary/            # Non-LLM parametric-gene spatial Leviathan
  member.py              # Evolutionary Member (inner-product gene vectors, mutation, opt-in learning)
  land.py                # Evolutionary Land (gene-driven `clear` passage decisions)
  island.py              # Evolutionary Island (fight/trade/colonize/land_distribute/reproduce/consume/step)
  engine.py              # Engine & SimulationConfig runner with DataFrame history export
  analyzer.py            # Analyzer & Tracer (gene matrix, variance, coalition clusters, PCA, KMeans)
  cli.py                 # CLI runner (`python -m evolutionary.cli`)

llm/                     # LLM-based governed Leviathan
  MetaIsland/            # LLM orchestrator (`metaIsland.py`), DAG engine, prompts, judge, contracts, physics
    base_island.py       # Strategic Island(GridIslandBase) — seasons, border raids, dividends, lineage
    base_member.py       # Strategic Member(IslandMemberBase) — fertility, spoilage, upkeep, lineage
    base_land.py         # Strategic Land(SharedLand) — Fertile Groves & World Landmarks
  kernel/                # WorldKernel, CanaryRunner, conservation, constitution, oracle, sandbox, store
  api/                   # FastAPI server (world, agents, actions, mechanisms, metrics, admin, discovery)
  static/                # Live observer dashboard (`dashboard.html`) & onboarding page (`index.html`)
  config/                # LLM model routing (`models.yaml`) & research loop config
  utils/                 # LLM eval_metrics.py & error_tags.py

scripts/                 # Entrypoints (`run_server.py`, `run_evolutionary.py`, `agents/`, smoke tests)
tests/                   # Pytest suite (`test_shared_core.py`, `test_evolutionary.py`, + LLM tests)
docs/                    # Design docs, personas, plans, game-mechanics
notebooks/               # Historical Jupyter exploration notebooks
research/                # Literature notes
archive/                 # Archived legacy code & artifacts
```

## Key Simulation Concepts (LLM Leviathan)

- **Round-based execution**: deterministic phases wired through a DAG graph engine (`new_round -> analyze -> propose_mechanisms -> canary -> agent_review -> execute_mechanisms -> agent_decisions -> execute_actions -> contracts -> produce -> consume -> environment -> log_status`)
- **Canary-tested governance**: mechanism proposals run against a deep copy of world state + Layer-0 conservation checks before agent voting; the judge is advisory.
- **Constitutional layering**: immutable kernel (determinism, Layer-0 conservation, event log integrity, canary-before-commit, checkpointing), amendable governance defaults, open world rules.

## Development Commands

```bash
# Run full test suite (offline, no LLM needed)
python -m pytest

# Run evolutionary simulation (non-LLM)
python scripts/run_evolutionary.py --members 30 --land 15x15 --rounds 100 --seed 42

# Run LLM API server + local live dashboard
python scripts/run_server.py --pace 5 --members 10

# E2E smoke test (requires live LLM)
python scripts/run_e2e_smoke.py

# Check LLM connectivity
python scripts/llm_access_check.py
```

## Important Constraints

- **Never run untrusted player code in the oracle process** (use `SubprocessSandbox`).
- **Deterministic replay is non-negotiable** — same seed + same events must produce identical state hashes (preserve RNG draw order in `shared/` and `llm/MetaIsland/base_*.py`).
- **Preserve Fly.io deployment contract** — `Dockerfile` copies `shared/`, `evolutionary/`, `llm/`, `scripts/`, installs editable, and runs `python scripts/run_server.py`.
- **Keep `evolutionary/` zero-LLM** — no OpenAI/API-key/network imports in `shared/` or `evolutionary/`.

## Knowledge Map & Communication Style

- **Plain everyday English up front**: In `lemmata/claims/*.md`, `lemmata/lenses/*.yaml`, and `lemmata/BACKTRACKS.md`, write every **title**, **summary** (main takeaway), **opening paragraph**, **cluster name**, and **edge note** in clear, everyday language—no internal code variable names or unexplained evolutionary-game-theory/graph-theory jargon up front.
- **Preserve full technical rigor below**: Keep exact equations, order parameters, code anchors, and verified citations under a `### Technical details` section in later paragraphs of each claim.
- **Paced explanations**: Explain unfamiliar research or design directions one topic per turn in plain words and point to relevant Knowledge Map cards (mirrors `AGENTS.md`).
- **Remote browser previews over Tailscale**: When launching `scripts/run_sandbox.py` or another local web server on a remote SSH host with Tailscale available, bind to `--host 0.0.0.0` and share the host's Tailscale URL (`http://<tailscale-hostname>:<port>` and `http://<tailscale-ip>:<port>` via `tailscale ip -4`) so the user can view it directly in Safari without an SSH tunnel (do not hardcode personal Tailscale IPs/domains in git).
