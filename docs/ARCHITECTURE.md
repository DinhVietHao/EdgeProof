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
engine/      Pure Python library. No I/O except explicit loaders. No web/db imports.
  engine/indicators/  engine/sim/  engine/validation/  engine/strategies/  engine/data/
  tests/              (unit + golden)
api/         FastAPI app: app/modules/<module>/{router,service,repo,schemas}.py
worker/      Job handlers + scheduler; imports engine and api modules (repo/service layers)
web/         Next.js app
infra/       docker compose files, Dockerfiles, migrations
docs/        PRODUCT, ARCHITECTURE, ENGINE-SPEC, adr/
scripts/     documentation checker; future data download and report generation
.codex/rules/ Repository command deny and prompt rules
Makefile     help and check-docs targets
.github/     Pull request template
```

## Dependency rules (to be enforced by import-linter and eslint boundary rules)
- engine → nothing project-internal.
- api, worker → engine. worker → api service/repo layers. api never imports worker.
- web → api only via OpenAPI-generated client.
- Modules inside api talk through service functions, not each other's repos/tables.

## Data
- Market data is not committed to git. `scripts/` downloads/loads it; parity data source: trading-copilot repo `apps/backend/data/XAU_*_data.csv` (semicolon CSV, `Date;Open;High;Low;Close;Volume`). Exact source commit and file hashes: ENGINE-SPEC §4 Parity reference values.
- Users bring their own data/API keys (D-004).

## Split criteria (when to extract a service)
Only if a module needs independent scaling beyond worker replicas, a separate deploy cadence, or a separate owner. Record as ADR first.

## Decisions log
Architecture changes → `docs/adr/NNNN-title.md` (context, decision, consequences). ADRs are append-only.
