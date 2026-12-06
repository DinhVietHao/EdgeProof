"""Check tracked Markdown conventions and relative link destinations."""

import argparse
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

BACKLOG = re.compile(r"\bB-\d{2}[a-z]?\b")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
LINK_START = re.compile(r"!?\[[^\]\n]*\]\(\s*")
REFERENCE = re.compile(r"^ {0,3}\[([^\]]+)\]:\s*<?([^\s>]+)>?")
REFERENCE_USE = re.compile(r"!?\[([^\]\n]+)\](?:\[([^\]\n]*)\])?(?!\()")


def visible_lines(path: Path) -> list[tuple[int, str]]:
    """Return numbered UTF-8 lines outside fenced code blocks; raise on I/O errors."""
    result: list[tuple[int, str]] = []
    fence_character = ""
    fence_length = 0
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        marker = FENCE.match(line)
        if not fence_character and not marker:
            result.append((number, line))
            continue
        if not fence_character and marker:
            fence_character = marker[1][0]
            fence_length = len(marker[1])
            continue
        if (
            marker
            and marker[1][0] == fence_character
            and len(marker[1]) >= fence_length
            and not line[marker.end() :].strip()
        ):
            fence_character = ""
    return result


def heading_slugs(lines: list[tuple[int, str]]) -> set[str]:
    """Return GitHub-style heading slugs, including duplicate suffixes."""
    counts: Counter[str] = Counter()
    slugs: set[str] = set()
    previous = ""
    for _, line in lines:
        heading = re.match(r"^ {0,3}#{1,6}\s+(.*?)(?:\s+#+\s*)?$", line)
        text = heading[1] if heading else ""
        if previous.strip() and re.fullmatch(r" {0,3}(?:=+|-+)\s*", line):
            text = previous.strip()
        previous = line
        if not text:
            continue
        text = re.sub(r"!?\[([^\]]+)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"<[^>]*>", "", text).lower()
        # GitHub heading IDs keep letters, numbers, marks, spaces and hyphens.
        slug = "".join(
            char
            for char in text
            if char in "- " or unicodedata.category(char)[0] in "LNM"
        )
        slug = slug.replace(" ", "-")
        candidate = slug
        while candidate in slugs:
            counts[slug] += 1
            candidate = f"{slug}-{counts[slug]}"
        slugs.add(candidate)
    return slugs


def destination_end(line: str, start: int) -> int:
    """Return the end of a balanced bare destination, or -1 if unclosed."""
    depth = 0
    escaped = False
    for position in range(start, len(line)):
        char = line[position]
        if escaped:
            escaped = False
            continue
        if depth == 0 and (char == ")" or char.isspace()):
            return position
        if char == "\\":
            escaped = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
    return -1


def inline_targets(line: str) -> list[str]:
    """Collect inline destinations, preserving nested parentheses in paths."""
    targets: list[str] = []
    for match in LINK_START.finditer(line):
        start = match.end()
        angle = line[start : start + 1] == "<"
        end = line.find(">", start + 1) if angle else destination_end(line, start)
        if end < 0:
            continue
        suffix = line[end + 1 :] if angle else line[end:]
        # CommonMark title delimiters close only after complete backslash pairs.
        if not re.fullmatch(
            r'\s*(?:"(?:[^"\\\n]|\\.)*"|\x27(?:[^\x27\\\n]|\\.)*\x27|'
            r"\((?:[^()\\\n]|\\.)*\))?\s*\).*",
            suffix,
        ):
            continue
        targets.append(line[start + 1 : end] if angle else line[start:end])
    return targets


def link_targets(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Collect inline and defined reference-link destinations with source line
    numbers.
    """
    definitions = {
        match[1].casefold(): match[2]
        for _, line in lines
        if (match := REFERENCE.match(line))
    }
    targets: list[tuple[int, str]] = []
    for number, line in lines:
        if REFERENCE.match(line):
            continue
        targets.extend((number, target) for target in inline_targets(line))
        labels = (
            (match[2] or match[1]).casefold() for match in REFERENCE_USE.finditer(line)
        )
        targets.extend(
            (number, definitions[label]) for label in labels if label in definitions
        )
    return targets


def check_file(path: Path) -> list[str]:
    """Return C1/C2 findings for a Markdown file; raise on unreadable source files."""
    lines = visible_lines(path)
    findings = [
        f"{path}:{number}: C1 backlog id {match[0]}"
        for number, line in lines
        for match in BACKLOG.finditer(line)
    ]
    for number, target in link_targets(lines):
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc:
            continue
        destination = path.parent / unquote(parsed.path) if parsed.path else path
        if not destination.exists():
            findings.append(f"{path}:{number}: C2 missing target {target}")
            continue
        if not parsed.fragment:
            continue
        if not destination.is_file() or unquote(parsed.fragment) not in heading_slugs(
            visible_lines(destination)
        ):
            findings.append(f"{path}:{number}: C2 missing anchor {target}")
    return findings


def main() -> int:
    """Check optional paths and print findings or a pass line, with exit codes 0–2."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    try:
        paths = args.paths
        if not paths:
            root = Path(
                subprocess.check_output(
                    ["git", "rev-parse", "--show-toplevel"],
                    text=True,
                ).strip()
            )
            tracked = subprocess.check_output(
                ["git", "ls-files", "-z", "--", "*.md"],
                cwd=root,
                text=True,
            )
            paths = [root / name for name in tracked.split("\0") if name]
        findings = [finding for path in paths for finding in check_file(path)]
    except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    if findings:
        print("\n".join(findings))
        return 1
    print(f"check-docs: OK, {len(paths)} files checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
