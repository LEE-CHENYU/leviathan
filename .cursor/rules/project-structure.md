# Leviathan Project Structure

```
leviathan/
├── shared/          # Common simulation core (member, land, island, metrics, save, settings, name_list)
├── evolutionary/    # Non-LLM programmatic spatial Leviathan (member, land, island, engine, analyzer, cli)
├── llm/             # LLM-based governed Leviathan (MetaIsland, kernel, api, static, config, utils)
├── scripts/         # Runnable launchers (run_evolutionary.py, run_server.py, agents/, smoke tests)
├── tests/           # Pytest suite (test_shared_core.py, test_evolutionary.py, and LLM tests)
├── docs/            # Design docs, personas, plans, game-mechanics
├── notebooks/       # Historical analysis notebooks
├── research/        # Literature notes
└── archive/         # Archived legacy code & artifacts
```

## Boundaries

- `shared/` must stay lightweight and free of LLM or web-framework dependencies.
- `evolutionary/` depends only on `shared/` and standard scientific libraries (no LLM/API-key imports).
- `llm/` depends on `shared/` and houses `MetaIsland/`, `kernel/`, `api/`, `static/`, `config/`, and `utils/`.
