# Engine executor commands

Run from the repository root:
- Lint: `uv run --locked --managed-python ruff check engine`
- Format check: `uv run --locked --managed-python ruff format --check engine`
- Type check: `uv run --locked --managed-python mypy engine`
- Test: `uv run --locked --managed-python pytest engine/tests`
- Parity indicator test (needs `EDGEPROOF_DATA_DIR`): `make test-parity`
- Regenerate reference trade files (needs `TRADING_COPILOT_DIR` and `EDGEPROOF_DATA_DIR`; run before `make test-parity`): `make parity-reference`

Read [ENGINE-SPEC §1 Invariants](../docs/ENGINE-SPEC.md#1-invariants-must-hold-each-needs-a-test)
and [§2 Golden / parity tests](../docs/ENGINE-SPEC.md#2-golden--parity-tests).
For package layout and dependencies, read ARCHITECTURE §Repo layout and
§Dependency rules in [ARCHITECTURE](../docs/ARCHITECTURE.md).
