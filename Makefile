.DEFAULT_GOAL := help

.PHONY: help check-docs lint test ci
help:
	@echo "help        List available targets"
	@echo "check-docs  Check Markdown conventions and links"
	@echo "lint        Check lint, formatting and types"
	@echo "test        Run engine and documentation tests"
	@echo "ci          Run all local CI gates"

check-docs:
	uv run --managed-python scripts/check_docs.py

lint:
	uv run --managed-python ruff check
	uv run --managed-python ruff format --check
	uv run --managed-python mypy

test:
	uv run --managed-python pytest

ci: check-docs lint test
