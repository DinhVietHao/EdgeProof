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
	@echo "test-parity   Compare indicators, signals and trades against the local parity dataset"
	@echo "parity-reference  Regenerate the trading-copilot reference files"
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
	@echo "smoke         Start the local Compose stack and check API and web"
	@echo "down          Stop the local Compose stack, keeping volumes"

check-docs:
	uv run --locked --managed-python scripts/check_docs.py

lint: lint-engine lint-api lint-worker lint-scripts lint-web

test: test-web
	uv run --locked --managed-python pytest

ci: check-docs lint test

.PHONY: lint-engine test-engine test-parity parity-reference lint-api test-api lint-worker test-worker lint-scripts test-scripts

lint-engine:
	uv run --locked --managed-python ruff check engine
	uv run --locked --managed-python ruff format --check engine
	uv run --locked --managed-python mypy engine

test-engine:
	uv run --locked --managed-python pytest engine/tests

test-parity:
	uv run --locked --managed-python pytest engine/tests_parity

parity-reference:
	@set -eu; \
	: "$${TRADING_COPILOT_DIR:?Set TRADING_COPILOT_DIR to the pinned trading-copilot checkout}"; \
	: "$${EDGEPROOF_DATA_DIR:?Set EDGEPROOF_DATA_DIR to the local parity data directory}"; \
	producer=$$(realpath "$$TRADING_COPILOT_DIR"); \
	data=$$(realpath "$$EDGEPROOF_DATA_DIR"); \
	head=$$(git -C "$$producer" rev-parse HEAD) || { echo "Cannot read trading-copilot HEAD" >&2; exit 1; }; \
	if [ "$$head" != ee60ee3b8fe7d242bba1b906313cc0a9328d08a0 ]; then \
		echo "Expected trading-copilot HEAD ee60ee3b8fe7d242bba1b906313cc0a9328d08a0, got $$head" >&2; exit 1; \
	fi; \
	status=$$(git -C "$$producer" status --porcelain); \
	if [ -n "$$status" ]; then echo "The trading-copilot checkout is dirty" >&2; exit 1; fi; \
	cd "$$producer/apps/backend"; \
	TRADING_COPILOT_DIR="$$producer" ./node_modules/.bin/tsx \
		"$(CURDIR)/engine/tests_parity/reference/trading_copilot_trades.ts" \
		"$$data/XAU_1h_data.csv" "$$data/parity"; \
	sha256sum "$$data/parity/trading-copilot-ee60ee3-signals.jsonl" \
		"$$data/parity/trading-copilot-ee60ee3-trades.jsonl" \
		"$$data/parity/trading-copilot-ee60ee3-summary.json"

lint-api:
	uv run --locked --managed-python ruff check api
	uv run --locked --managed-python ruff format --check api
	uv run --locked --managed-python mypy api

test-api:
	uv run --locked --managed-python pytest api/tests

lint-worker:
	uv run --locked --managed-python ruff check worker
	uv run --locked --managed-python ruff format --check worker
	uv run --locked --managed-python mypy worker

test-worker:
	uv run --locked --managed-python pytest worker/tests

lint-scripts:
	uv run --locked --managed-python ruff check scripts
	uv run --locked --managed-python ruff format --check scripts
	uv run --locked --managed-python mypy scripts

test-scripts:
	uv run --locked --managed-python pytest scripts/tests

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

.PHONY: up smoke down
up:
	@test -f .env || { echo "Missing .env: copy .env.example to .env before running make up." >&2; exit 1; }
	docker compose up -d --build --wait --wait-timeout 60

smoke:
	@if docker compose up -d --wait --wait-timeout 120 && \
		api_health=$$(curl -fsS http://127.0.0.1:8000/health) && \
		printf 'API health: %s\n' "$$api_health" && \
		test "$$api_health" = '{"status":"ok"}' && \
		curl -fsS -o /dev/null http://127.0.0.1:3000/; then \
		echo "Web check passed"; \
	else \
		docker compose ps; \
		docker compose logs --no-color; \
		exit 1; \
	fi

down:
	docker compose down
