# AGENTS.md — rules for coding agents (Codex, Claude Code). Keep ≤ 150 lines.

Project: EdgeProof. Read on demand: docs/ARCHITECTURE.md (layout, dependency rules), docs/ENGINE-SPEC.md (engine invariants — MUST read before any engine/ change), docs/PRODUCT.md. Part-level AGENTS.md files (engine/, api/, worker/, web/) hold exact commands.

## Environment
- Machine-specific facts (OS, shell, paths, tool versions) live in the executor's global AGENTS.md (`~/.codex/AGENTS.md`), not here.
- Line endings: LF everywhere, enforced by `.gitattributes`. Check line endings with git (`git ls-files --eol`), never by raw byte comparison.

## Commands (root)
| Target | Does |
|---|---|
| `make help` | List available targets |
| `make check-docs` | Check Markdown conventions and links |
| `make sync` | Sync Python workspace dependencies |
| `make sync-web` | Sync web dependencies from lockfile |
| `make lint` | Check lint, formatting and types |
| `make test` | Run all workspace and documentation tests |
| `make ci` | Run all local CI gates |
| `make lint-engine` | Check engine lint, formatting and types |
| `make test-engine` | Run engine tests |
| `make lint-api` | Check API lint, formatting and types |
| `make test-api` | Run API tests |
| `make lint-worker` | Check worker lint, formatting and types |
| `make test-worker` | Run worker tests |
| `make lint-scripts` | Check scripts lint, formatting and types |
| `make test-scripts` | Run scripts tests |
| `make lint-web` | Check web lint and types |
| `make test-web` | Run web tests |
| `make build-web` | Build web for production |
| `make up` | Build and start the local Compose stack |
| `make smoke` | Start the local Compose stack and check API and web |
| `make down` | Stop the local Compose stack, keeping volumes |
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
- Never type metrics into docs or README. A metric in a doc comes from a tracked script under `scripts/`.
- No new dependency without stating why in the report.
- Do not commit data files, secrets, `.env`, or model weights.
- At the end, put `git diff --stat` and the staged file list in the report.

## Git
- Branch from `develop`: `<type>/<part>/<short-desc>`; type ∈ feat, fix, refactor, chore, docs, test, perf, ci (`ci` only when every changed file is under `.github/workflows/`); part ∈ engine, api, worker, web, infra, repo.
- Stage explicit paths only; review the staged diff before commit.
- One Conventional Commit (English) per verified task: `type(part): summary` + body (what, why).
- Never amend, rebase, or force-push. Sync with `git merge develop`.
- Merge conflict: list every hunk dropped from either side in the report before committing.
- No push, PR, merge, or GitHub write unless the prompt permits it. One write per action, then read back to confirm.
- No AI signature anywhere: no Co-authored-by, "Generated with", or session links in commits, PRs, comments.

## Code quality
Priority when goals conflict: correct > readable > maintainable > fast. Speed wins only with a measurement.
Long but clear beats short but clever. A junior developer must be able to follow every function.

### Readable
- Names say what the thing is, in domain words (`entry_price`, `atr_period`). Put units in names when not obvious (`timeout_s`, `risk_pct`).
- One function does one job. If its name needs "and", split it.
- At most 2 levels of nesting inside a function; use guard clauses and early returns.
- Nesting count means nested blocks in one function as counted by ruff PLR1702 (pylint R1702).
- No magic numbers: named constants or explicit parameters.
- Comments explain why (decision, trade-off, formula source), not what. Every non-obvious formula names its source (e.g. "ATR, Wilder smoothing").
- Public functions and classes have a docstring: purpose, inputs with units, output, errors raised.
- Python: type hints everywhere; frozen dataclasses/Pydantic for parameters. TS: strict mode; no `any` without a comment explaining why.

### Maintainable and extensible
- Put code in the module that owns the concept; respect docs/ARCHITECTURE.md dependency rules.
- Calculations are pure functions; I/O stays at the edges (loaders, api routes, worker jobs).
- Extend through seams that are needed now (a parameter, a function signature shared by 2+ real implementations). No abstraction, base class, or registry for a single implementation.
- When the same non-test logic appears a second time, extract one shared function.
- Fail fast with a message that names the bad value; never swallow exceptions.
- Every change keeps or adds tests for the behavior it touches; test names describe the behavior.

### Performance
- Optimize only after measuring; put before/after numbers from a script in the report.
- Engine: vectorize with NumPy/pandas where it stays readable. Bar-by-bar loops are allowed where order matters (event simulation), with a comment saying why.
- Choose data structures for the access pattern (dict lookup, not list scan, for repeated lookups).

### Enforced by tools
Thresholds (complexity, argument count; line length and import order for Python) live in ruff/mypy/eslint config, not here. Fix a failing check by restructuring; a `noqa`/`eslint-disable` needs a reason in the code comment and in the report.

## Reports and task state
- Location and file names for reports and task state: the executor's global AGENTS.md (for Codex: `~/.codex/AGENTS.md`). Never write reports or task state inside the repo (D-020).
- Report: English, ≤ 30 KB. Sections: Summary, Changes (file:line), Gate results, Every problem found and how it was resolved, DECISIONS NEEDED, Next. In chat print only the path.
- Task state: lines `branch:`, `pr: <n|none>`, `last report:`, `next:`. Update it at every stop so a new chat can resume from it.
- Write report and task-state files with the agent's file-writing tool, not shell redirection. If a shell here-document is the only option, quote the delimiter (`<<'EOF'`) and choose one that occurs on no line of the content: a content line equal to the delimiter ends the document and the shell runs the rest as commands.
