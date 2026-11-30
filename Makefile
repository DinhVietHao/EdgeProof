.DEFAULT_GOAL := help

.PHONY: help check-docs lint test ci
help:
	@echo "help        List available targets"
	@echo "check-docs  Check Markdown conventions and links"
	@echo "lint        Check lint, formatting and types"
	@echo "test        Run all workspace and documentation tests"
	@echo "ci          Run all local CI gates"

check-docs:
	uv run --managed-python scripts/check_docs.py

lint: lint-engine lint-api lint-worker lint-scripts

test:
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
