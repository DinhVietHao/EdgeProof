.DEFAULT_GOAL := help

.PHONY: help check-docs lint test ci
help:
	@echo "help          List available targets"
	@echo "check-docs    Check Markdown conventions and links"
	@echo "sync          Sync Python workspace dependencies"
	@echo "sync-web      Sync web dependencies from lockfile"
	@echo "lint          Check lint, formatting and types"
	@echo "test          Run all workspace and documentation tests"
	@echo "ci            Run all local CI gates"
	@echo "lint-engine   Check engine lint, formatting and types"
	@echo "test-engine   Run engine tests"
	@echo "lint-api      Check API lint, formatting and types"
	@echo "test-api      Run API tests"
	@echo "lint-worker   Check worker lint, formatting and types"
	@echo "test-worker   Run worker tests"
	@echo "lint-scripts  Check scripts lint, formatting and types"
	@echo "test-scripts  Run scripts tests"
	@echo "lint-web      Check web lint and types"
	@echo "test-web      Run web tests"
	@echo "build-web     Build web for production"
	@echo "up            Build and start the local Compose stack"
	@echo "down          Stop the local Compose stack, keeping volumes"

check-docs:
	uv run --managed-python scripts/check_docs.py

lint: lint-engine lint-api lint-worker lint-scripts lint-web

test: test-web
	uv run --managed-python pytest

ci: check-docs lint test

.PHONY: lint-engine test-engine lint-api test-api lint-worker test-worker lint-scripts test-scripts

lint-engine:
	uv run --managed-python ruff check engine
	uv run --managed-python ruff format --check engine
	uv run --managed-python mypy engine

test-engine:
	uv run --managed-python pytest engine/tests

lint-api:
	uv run --managed-python ruff check api
	uv run --managed-python ruff format --check api
	uv run --managed-python mypy api

test-api:
	uv run --managed-python pytest api/tests

lint-worker:
	uv run --managed-python ruff check worker
	uv run --managed-python ruff format --check worker
	uv run --managed-python mypy worker

test-worker:
	uv run --managed-python pytest worker/tests

lint-scripts:
	uv run --managed-python ruff check scripts
	uv run --managed-python ruff format --check scripts
	uv run --managed-python mypy scripts

test-scripts:
	uv run --managed-python pytest scripts/tests

.PHONY: sync
sync:
	uv sync --all-packages --locked --managed-python

.PHONY: sync-web lint-web test-web build-web
sync-web:
	pnpm -C web install --frozen-lockfile

lint-web:
	pnpm -C web lint
	pnpm -C web typecheck

test-web:
	pnpm -C web test

build-web:
	pnpm -C web build

.PHONY: up down
up:
	@test -f .env || { echo "Missing .env: copy .env.example to .env before running make up." >&2; exit 1; }
	docker compose up -d --build --wait --wait-timeout 60

down:
	docker compose down
