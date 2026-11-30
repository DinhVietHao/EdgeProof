# Worker executor commands

Run from the repository root:
- Lint: `uv run --managed-python ruff check worker`
- Format check: `uv run --managed-python ruff format --check worker`
- Type check: `uv run --managed-python mypy worker`
- Test: `uv run --managed-python pytest worker/tests`

For package layout and dependencies, read ARCHITECTURE §Repo layout and
§Dependency rules in [ARCHITECTURE](../docs/ARCHITECTURE.md).
