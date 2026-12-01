"""Check the Python import boundaries documented in docs/ARCHITECTURE.md."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RULES = {
    "engine": (Path("engine/src/engine"), frozenset({"api", "worker"})),
    "api": (Path("api/src/api"), frozenset({"worker"})),
    "worker": (Path("worker/src/worker"), frozenset({"api"})),
}


def _imported_modules(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [node.module]
    return []


def _violations(
    source: str | bytes, filename: str, forbidden: frozenset[str]
) -> list[str]:
    return [
        f"{filename}:{node.lineno}: forbidden import {module}"
        for node in ast.walk(ast.parse(source, filename=filename))
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for module in _imported_modules(node)
        if module.partition(".")[0] in forbidden
    ]


def test_detects_absolute_imports() -> None:
    """Report each forbidden absolute import with its full module and line."""
    source = (
        "import worker\n"
        "import engine, worker.x as y\n"
        "from worker import x\n"
        "from worker.x import y\n"
    )
    assert _violations(source, "sample.py", RULES["api"][1]) == [
        "sample.py:1: forbidden import worker",
        "sample.py:2: forbidden import worker.x",
        "sample.py:3: forbidden import worker",
        "sample.py:4: forbidden import worker.x",
    ]


def test_detects_nested_imports() -> None:
    """Inspect imports in function bodies and type-checking blocks."""
    source = (
        "from typing import TYPE_CHECKING\n"
        "def load():\n"
        "    import worker\n"
        "if TYPE_CHECKING:\n"
        "    from worker.types import Job\n"
    )
    assert _violations(source, "sample.py", RULES["api"][1]) == [
        "sample.py:3: forbidden import worker",
        "sample.py:5: forbidden import worker.types",
    ]


def test_ignores_relative_and_allowed_imports() -> None:
    """Allow relative imports and absolute imports outside the forbidden names."""
    source = (
        "from . import x\n"
        "from .a import b\n"
        "from .worker import x\n"
        "import workerish\n"
        "import engine\n"
    )
    assert _violations(source, "sample.py", RULES["api"][1]) == []


def test_python_import_boundaries() -> None:
    """Scan each part's Python sources and report all boundary violations."""
    violations: list[str] = []
    for part, (source_dir, forbidden) in RULES.items():
        paths = sorted((ROOT / source_dir).rglob("*.py"))
        print(f"{part}: {len(paths)} Python files scanned")
        assert paths, f"No Python files found under {source_dir}"
        for path in paths:
            filename = path.relative_to(ROOT).as_posix()
            violations.extend(_violations(path.read_bytes(), filename, forbidden))
    assert not violations, "\n" + "\n".join(violations)
