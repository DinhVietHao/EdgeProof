# Api executor commands

Run from the repository root:
- Lint: `uv run --managed-python ruff check api`
- Format check: `uv run --managed-python ruff format --check api`
- Type check: `uv run --managed-python mypy api`
- Test: `uv run --managed-python pytest api/tests`

For package layout and dependencies, read ARCHITECTURE §Repo layout and
§Dependency rules in [ARCHITECTURE](../docs/ARCHITECTURE.md).
