# AGENTS.md — rules for coding agents (Codex, Claude Code). Keep ≤ 150 lines.

Project: EdgeProof. Read on demand: docs/ARCHITECTURE.md (layout, dependency rules), docs/ENGINE-SPEC.md (engine invariants — MUST read before any engine/ change), docs/PRODUCT.md. Part-level AGENTS.md files (engine/, api/, worker/, web/) hold exact commands once those parts exist.

## Environment
- Machine-specific facts (OS, shell, paths, tool versions) live in the executor's global AGENTS.md (`~/.codex/AGENTS.md`), not here.
- Line endings: LF everywhere, enforced by `.gitattributes`. Check line endings with git (`git ls-files --eol`), never by raw byte comparison.

## Commands (root)
Planned targets. Until the Makefile exists, report a target as "unavailable" — never substitute another command silently.
| Target | Does |
|---|---|
| `make up` / `make down` | Start/stop full stack via docker compose |
| `make check` | lint + format-check + typecheck + tests for all parts |
| `make check-<part>` | Same for engine, api, worker, web |
| `make golden` | Engine golden/parity tests (ENGINE-SPEC §2 Golden / parity tests) |
Tools: Python via `uv` (ruff, mypy --strict, pytest); TS via `pnpm` (eslint, tsc --noEmit, vitest). Never run lint with auto-fix inside a check.

## Before any change
- Record `git rev-parse HEAD` and `git status --short` in the report.
- Read the part's AGENTS.md if it exists. For engine/: read ENGINE-SPEC §1 Invariants.

## Work rules
- Stay inside the prompt's allowed paths. Out-of-scope findings → report, not code.
- Fix root causes. Do not raise timeouts, skip tests, or loosen assertions to get green.
- A skipped or mocked test is not coverage of the real thing; say so in the report.
- Exit code 0 alone is not success; check the output the gate names.
- No polling loops. One wait ≤ 60 s. Stop and report when the prompt's Budget is reached.
- Never type metrics into docs/README; regenerate via `scripts/`.
- No new dependency without stating why in the report.
- Do not commit data files, secrets, `.env`, model weights, or `reports/`.
- At the end, put `git diff --stat` and the staged file list in the report.

## Git
- Branch from `develop`: `<type>/<part>/<short-desc>`; type ∈ feat, fix, refactor, chore, docs, test, perf; part ∈ engine, api, worker, web, infra, repo.
- Stage explicit paths only; review the staged diff before commit.
- One Conventional Commit (English) per verified task: `type(part): summary` + body (what, why).
- Never amend, rebase, or force-push. Sync with `git merge develop`.
- Merge conflict: list every hunk dropped from either side in the report before committing.
- No push, PR, merge, or GitHub write unless the prompt permits it. One write per action, then read back to confirm.
- No AI signature anywhere: no Co-authored-by, "Generated with", or session links in commits, PRs, comments.

## Code style
- Clear names, small single-purpose functions, early returns, shallow nesting, named constants.
- No clever one-liners or speculative abstractions. A junior dev must be able to follow it.
- Python: type hints everywhere, dataclasses/Pydantic for params, vectorized NumPy where it is clearer and faster.
- TS: strict mode, no `any` without a comment explaining why.

## Reports and task state
- Folder: `reports/` at repo root (gitignored).
- Report: `reports/<task-id>-<yyyymmdd-hhmm>.md`, English, ≤ 30 KB. Sections: Summary, Changes (file:line), Gate results, Every problem found and how it was resolved, DECISIONS NEEDED, Next. In chat print only the path.
- Task state: `reports/<task-id>-resources.md`, lines `branch:`, `pr: <n|none>`, `last report:`, `next:`. Update it at every stop so a new chat can resume from it.
