"""Regression coverage for Markdown link destinations and checker exit codes."""

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.check_docs import check_file, link_targets

CHECKER = Path(__file__).resolve().parents[1] / "check_docs.py"
TITLE_CASES = [
    pytest.param(r"a \{close} b{close}", True, id="one-backslash-inner"),
    pytest.param(r"a \\\{close} b{close}", True, id="three-backslashes-inner"),
    pytest.param(r"a \\{close} b{close}", False, id="two-backslashes-inner"),
    pytest.param("a {close} b{close}", False, id="unescaped-inner"),
    pytest.param(r"a \\{close}", True, id="escaped-backslash-before-close"),
    pytest.param(r"a \{close}", False, id="escaped-sole-closing-delimiter"),
    pytest.param("a \\", False, id="terminal-backslash-without-close"),
]


def test_missing_nested_parenthesis_link_reports_c2(tmp_path: Path) -> None:
    """Report the full missing destination from the review fixture."""
    source = tmp_path / "source.md"
    source.write_text("[missing](missing(a(b)).md)", encoding="utf-8")
    assert check_file(source) == [f"{source}:1: C2 missing target missing(a(b)).md"]


def test_valid_nested_parenthesis_link_resolves(tmp_path: Path) -> None:
    """Accept a real target whose filename contains nested parentheses."""
    target = tmp_path / "valid(a(b)).md"
    target.write_text("# Target\n", encoding="utf-8")
    source = tmp_path / "source.md"
    source.write_text("[valid](valid(a(b)).md#target)", encoding="utf-8")
    assert check_file(source) == []


@pytest.mark.parametrize(
    ("markdown", "targets"),
    [
        ("[a](plain.md)", ["plain.md"]),
        ('[a](plain.md "title")', ["plain.md"]),
        (r'[a](plain.md "a \" b")', ["plain.md"]),
        (r"[a](plain.md 'a \' b')", ["plain.md"]),
        (r"[a](plain.md (a \) b))", ["plain.md"]),
        ("[a](<a b.md>)", ["a b.md"]),
        ("![a](image(a(b)).png)", ["image(a(b)).png"]),
        ("[a](one.md) [b](two.md)", ["one.md", "two.md"]),
        ("[a](unclosed(a.md)", []),
        ("[a][ref]\n[ref]: target.md", ["target.md"]),
    ],
)
def test_link_destination_forms(markdown: str, targets: list[str]) -> None:
    """Preserve ordinary inline, image, title and reference destinations."""
    lines = list(enumerate(markdown.splitlines(), 1))
    assert [target for _, target in link_targets(lines)] == targets


def test_cli_success_prints_exact_file_count(tmp_path: Path) -> None:
    """Print one pass line for the two Markdown files checked."""
    source = tmp_path / "source.md"
    source.write_text("[target](target.md#target)\n", encoding="utf-8")
    target = tmp_path / "target.md"
    target.write_text("# Target\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(CHECKER), str(source), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout == "check-docs: OK, 2 files checked\n"
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[bad](missing(a(b)).md)", "C2 missing target missing(a(b)).md"),
        pytest.param(
            r'[a](missing.md "a \" b")',
            "C2 missing target missing.md",
            id="escaped-double-quote-title",
        ),
        pytest.param(
            r"[a](missing.md 'a \' b')",
            "C2 missing target missing.md",
            id="escaped-single-quote-title",
        ),
        pytest.param(
            r"[a](missing.md (a \) b))",
            "C2 missing target missing.md",
            id="escaped-parenthesis-title",
        ),
        ("B-99", "C1 backlog id B-99"),
    ],
)
def test_cli_findings_print_only_the_finding(
    tmp_path: Path, content: str, message: str
) -> None:
    """Keep exit code 1 and the exact finding output."""
    source = tmp_path / "source.md"
    source.write_text(content, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(CHECKER), str(source)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert result.stdout == f"{source}:1: {message}\n"
    assert result.stderr == ""


def test_cli_unreadable_source_returns_usage_error(tmp_path: Path) -> None:
    """Keep exit code 2 and argparse error text for unreadable files."""
    result = subprocess.run(
        [sys.executable, str(CHECKER), str(tmp_path / "absent.md")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "error:" in result.stderr
    assert "check-docs: OK" not in result.stderr


@pytest.mark.parametrize(("opening", "closing"), [('"', '"'), ("'", "'"), ("(", ")")])
@pytest.mark.parametrize(("title", "is_link"), TITLE_CASES)
def test_title_escape_pairs_extract_only_valid_links(
    opening: str, closing: str, title: str, is_link: bool
) -> None:
    """Consume backslashes in pairs before deciding whether a title closes."""
    markdown = f"[a](missing.md {opening}{title.format(close=closing)})"
    assert link_targets([(1, markdown)]) == ([(1, "missing.md")] if is_link else [])


@pytest.mark.parametrize(("opening", "closing"), [('"', '"'), ("'", "'"), ("(", ")")])
@pytest.mark.parametrize(("title", "is_link"), TITLE_CASES)
def test_title_escape_pairs_cli_reports_only_valid_links(
    tmp_path: Path, opening: str, closing: str, title: str, is_link: bool
) -> None:
    """Check real files for exact C2 output or a pass line for malformed links."""
    source = tmp_path / "source.md"
    source.write_text(
        f"[a](missing.md {opening}{title.format(close=closing)})", encoding="utf-8"
    )
    result = subprocess.run(
        [sys.executable, str(CHECKER), str(source)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == int(is_link)
    assert result.stdout == (
        f"{source}:1: C2 missing target missing.md\n"
        if is_link
        else "check-docs: OK, 1 files checked\n"
    )
    assert result.stderr == ""
