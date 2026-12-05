# Api executor commands

Run from the repository root:
- Lint: `uv run --locked --managed-python ruff check api`
- Format check: `uv run --locked --managed-python ruff format --check api`
- Type check: `uv run --locked --managed-python mypy api`
- Test: `uv run --locked --managed-python pytest api/tests`

For package layout and dependencies, read ARCHITECTURE §Repo layout and
§Dependency rules in [ARCHITECTURE](../docs/ARCHITECTURE.md).
