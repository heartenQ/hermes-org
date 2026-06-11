# Hermes-Org — Development Guide

## Development Environment

```bash
# Use the hermes-agent venv or create your own
source ../hermes-agent/venv/bin/activate  # or: python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Project Architecture

Hermes-Org is an **independent project** that depends on hermes-agent as a library.
It does NOT fork hermes. Core hermes modules (AIAgent, tool registry, gateway framework)
are imported from the installed `hermes-agent` package.

### Layer Map

```
hermes-org/
├── server.py       → entry point, starts gateway + web
├── config.py       → configuration (yaml + env, singleton)
├── memory/         → replaces hermes memory plugins
│   ├── store.py    →   per-user SQLite (sessions, messages, memories, FTS5)
│   ├── session.py  →   high-level SessionManager wrapper
│   └── shared.py   →   team-wide shared memory store
├── skills/         → wraps hermes skills tool
│   ├── loader.py   →   three-layer merge (builtin→baseline→user)
│   └── sync.py     →   manifest-based baseline sync with hash tracking
├── rag/            → embedded RAG (ported from ragflow)
│   ├── chunker.py      →   text → overlapping chunks
│   ├── embedding.py    →   fake/openai backends for text embedding
│   ├── vector_store.py →   SQLite-backed brute-force cosine similarity search
│   └── tool.py         →   ragflow_retrieve tool for agent use
├── gateway/        → feishu-only messaging
│   ├── app.py      →   gateway startup stub
│   └── feishu.py   →   event parsing, user extraction, signature verification
├── web/            → FastAPI management interface
│   ├── app.py      →   app factory
│   └── routes/     →   /api/knowledge, /api/knowledge/{kb}/documents, /api/admin
└── tools/          → team-specific tool extensions
```

### Key Dependencies

- `hermes-agent>=0.13.0` — AIAgent, tool registry, gateway framework, hermes_state
- `fastapi` — Web management API
- `sqlite3` (stdlib) — memory + vector store

### Data Isolation

Each user is identified by Feishu `open_id`. User data lives at `data/users/{open_id}/`:

```
data/users/{open_id}/
├── memory.db       # sessions, messages (FTS5), memories
└── skills/         # personal custom skills
```

Team-shared data at `data/shared/`:

```
data/shared/
├── memory.db       # shared memories with shared_by field
└── vector_store/   # RAG vector database (vectors.db)
```

## Testing

- **Framework**: pytest + pytest-asyncio + pytest-cov
- **TDD**: tests first, then implementation
- **Coverage target**: ≥85% overall
- **Test count**: 145+ tests across 6 modules
- **Fake implementations** in `tests/fakes/` for embeddings and feishu events

### Running Tests

```bash
pytest tests/ -v                          # all tests
pytest tests/test_memory/ -v              # memory module only
pytest tests/ --cov=hermes_org --cov-report=term  # with coverage
```

### Test Organization

```
tests/
├── conftest.py              # shared fixtures (temp_dir, test_config, user_id)
├── fakes/                   # test doubles
│   ├── feishu_events.py     #   feishu event payload builders
│   └── embedding.py         #   deterministic fake embeddings
├── test_config.py           # config tests (25)
├── test_integration.py      # cross-module integration tests (4)
├── test_memory/             # memory tests (49)
├── test_skills/             # skills tests (17)
├── test_rag/                # RAG tests (28)
├── test_gateway/            # gateway tests (9)
└── test_web/                # web API tests (13)
```

## Configuration

Configuration is layered (highest priority first):
1. Environment variables (`HERMES_ORG_*`, `FEISHU_*`)
2. `config.yaml` file
3. Code defaults

See `hermes_org/config.py` for all config keys and defaults.

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| Hermes as library dep, not fork | Clean module boundaries, can track hermes updates |
| Per-user SQLite | Zero ops, natural isolation, compatible with hermes FTS5 |
| Three-layer skills | Team baseline + personal customization, hash-based conflict detection |
| Brute-force cosine similarity | < 100k chunks: fast enough, zero additional deps |
| Fake embedding backend | Enables testing without API calls, deterministic |
| Single process (gateway + web) | Simple deployment, shared agent instance |
