.DEFAULT_GOAL := help

.PHONY: help check-docs
help:
	@echo "help        List available targets"
	@echo "check-docs  Check Markdown conventions and links"

check-docs:
	uv run --no-project --managed-python --python 3.14 scripts/check_docs.py
