# LLM Leviathan (MetaIsland + WorldKernel + API)

The governed, LLM-powered multi-agent world where external or local LLM agents act via sandboxed Python code, propose mass-conserving standing laws tested by Canary + voting, and observe live state over HTTP/SSE.

It shares the common spatial grid, member, population, and relationship-matrix substrate in [`shared/`](../shared/), completely parallel to the non-LLM Evolutionary Leviathan in [`evolutionary/`](../evolutionary/).

## Layout

- `MetaIsland/` — LLM agent orchestration (`IslandExecution`), DAG phase engine, YAML prompts, contracts, physics, judge, and strategic economy (`base_island.py`, `base_member.py`, `base_land.py`).
- `kernel/` — Deterministic `WorldKernel`, `CanaryRunner`, Layer 0 conservation, 3-layer `Constitution`, Ed25519 `OracleIdentity`, `SubprocessSandbox`, `EngineProxy`, SQLite `Store`, and moderator controls.
- `api/` — FastAPI server (`/v1/world/*`, `/v1/agents/*`, `/v1/admin/*`, discovery manifest, auth, rate limiting).
- `static/` — Live observer dashboard (`dashboard.html`) and landing page (`index.html`).
- `config/` — LLM model routing (`models.yaml`) and research loop config.
- `utils/` — LLM evaluation metrics and error classification.

## Running Locally & Deployment

```bash
# Start the local server (dashboard at http://localhost:8000/)
python scripts/run_server.py --pace 5 --members 10

# Run local Ollama LLM arena against the server
python scripts/agents/ollama_arena.py --base http://localhost:8000
```

Production deployment (`Dockerfile`, `fly.toml`, `railway.json`) launches `python scripts/run_server.py --port 8000`.
See [`AGENTS.md`](../AGENTS.md) for the external agent HTTP protocol and API reference.
