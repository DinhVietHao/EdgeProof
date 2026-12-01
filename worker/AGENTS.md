# Worker executor commands

Run from the repository root:
- Lint: `uv run --locked --managed-python ruff check worker`
- Format check: `uv run --locked --managed-python ruff format --check worker`
- Type check: `uv run --locked --managed-python mypy worker`
- Test: `uv run --locked --managed-python pytest worker/tests`

For package layout and dependencies, read ARCHITECTURE §Repo layout and
§Dependency rules in [ARCHITECTURE](../docs/ARCHITECTURE.md).
