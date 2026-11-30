# ARCHITECTURE (D-002, D-003)

Modular monolith, containerized. One engine, imported — never re-implemented.

## Containers (docker compose)
| Service | Tech | Role |
|---|---|---|
| web | Next.js (TS) | UI for Validator, Copilot, Research |
| api | FastAPI (Python) | HTTP API, auth, validation (Pydantic), enqueues jobs |
| worker | Python (own entrypoint, same uv workspace as api) | Runs backtests/reports and scheduled paper bots from Redis queue |
| postgres | PostgreSQL + TimescaleDB | Users, journal, jobs, reports; candles as hypertables |
| redis | Redis | Job queue, cache |

## Repo layout
```
engine/      Pure Python library: src/engine/, tests/, AGENTS.md.
api/         FastAPI liveness app: src/api/app.py, tests/, AGENTS.md; depends on engine.
worker/      Signal-aware worker process: src/worker/, tests/, AGENTS.md; depends on engine.
web/         Standalone Next.js (TS) app: app/, tests/, AGENTS.md.
docker/      Shared Python Dockerfile for API and worker runtime images.
compose.yaml Local postgres, redis, api, worker, web stack with health checks.
docs/        PRODUCT, ARCHITECTURE, ENGINE-SPEC, OPERATIONS, adr/
scripts/     Documentation checker (check_docs.py)
.codex/rules/ Repository command deny and prompt rules
Makefile     Documentation checks, lint/test/ci, web build, Compose up/down.
.github/     Pull request template and per-part CI workflow.
```

## Dependency rules
- engine → nothing project-internal.
- api, worker → engine. worker → api service/repo layers. api never imports worker.
- web → api only via OpenAPI-generated client.
- Modules inside api talk through service functions, not each other's repos/tables.
- engine, api and worker imports are checked by `scripts/tests/test_import_boundaries.py` (static scan of each part's `src/`; dynamic imports not covered). While api has no service/repo layer, any worker → api import fails.

## Data
- Market data is not committed to git. `scripts/` downloads/loads it; parity data source: trading-copilot repo `apps/backend/data/XAU_*_data.csv` (semicolon CSV, `Date;Open;High;Low;Close;Volume`). Exact source commit and file hashes: ENGINE-SPEC §4 Parity reference values.
- Users bring their own data/API keys (D-004).

## Split criteria (when to extract a service)
Only if a module needs independent scaling beyond worker replicas, a separate deploy cadence, or a separate owner. Record as ADR first.

## Decisions log
Architecture changes → `docs/adr/NNNN-title.md` (context, decision, consequences). ADRs are append-only.
