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


@pytest.mark.parametrize(
    ("content", "expected_code", "message"),
    [
        ("# Valid\n", 0, ""),
        ("[bad](missing(a(b)).md)", 1, "C2 missing target missing(a(b)).md"),
        pytest.param(
            r'[a](missing.md "a \" b")',
            1,
            "C2 missing target missing.md",
            id="escaped-double-quote-title",
        ),
        pytest.param(
            r"[a](missing.md 'a \' b')",
            1,
            "C2 missing target missing.md",
            id="escaped-single-quote-title",
        ),
        pytest.param(
            r"[a](missing.md (a \) b))",
            1,
            "C2 missing target missing.md",
            id="escaped-parenthesis-title",
        ),
        ("B-99", 1, "C1 backlog id B-99"),
    ],
)
def test_cli_exit_codes(
    tmp_path: Path, content: str, expected_code: int, message: str
) -> None:
    """Verify the real CLI's success and finding exit codes and messages."""
    source = tmp_path / "source.md"
    source.write_text(content, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(CHECKER), str(source)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_code
    assert message in result.stdout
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
    assert "error:" in result.stderr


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
    """Check real files for exact C2 output or silent success for malformed links."""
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
        f"{source}:1: C2 missing target missing.md\n" if is_link else ""
    )
    assert result.stderr == ""
