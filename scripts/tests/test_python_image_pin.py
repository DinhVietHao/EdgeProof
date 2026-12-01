"""Check that all Python base images use the repository interpreter version."""

import re
import unittest
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ESCAPE_DIRECTIVE = re.compile(r"#[ \t]*escape[ \t]*=", re.IGNORECASE)
LINE_CONTINUATION = re.compile(r"(?<!\\)\\[ \t]*$")
IMAGE_COMPONENT = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
IMAGE_REFERENCE = (
    r"(?:(?:[A-Za-z0-9.-]+|\[[0-9A-Fa-f:]+\])(?::[0-9]+)?/)?"
    rf"{IMAGE_COMPONENT}(?:/{IMAGE_COMPONENT})*"
    r"(?::[A-Za-z0-9_][A-Za-z0-9_.-]*)?"
    r"(?:@[A-Za-z0-9_+.-]+:[A-Za-z0-9=_-]+)?"
)
FROM_IMAGE = re.compile(
    r"(?i:FROM)[ \t]+(?:--platform=[^ \t]+[ \t]+)?"
    rf"(?P<image>{IMAGE_REFERENCE})(?:[ \t]+(?i:AS)[ \t]+[A-Za-z][A-Za-z0-9_.-]*)?"
)
PYTHON_IMAGE = re.compile(r"(?:(?:docker\.io/)?library/|docker\.io/)?python(?=[:@]|$)")
PATCH_VERSION = re.compile(r"(\d+\.\d+\.\d+)(?=[-_@]|$)")


def _logical_instructions(dockerfile: str) -> Iterator[str]:
    continued = ""
    for line in dockerfile.removeprefix("\ufeff").splitlines():
        stripped = line.strip()
        if ESCAPE_DIRECTIVE.match(stripped):
            raise AssertionError(
                f"unsupported FROM syntax: escape directive {stripped!r}"
            )
        if not stripped or stripped.startswith("#"):
            continue
        continuation = LINE_CONTINUATION.search(line)
        if continuation is not None:
            continued += line[: continuation.start()]
            continue
        yield (continued + line).strip()
        continued = ""
    if continued.strip():
        # Keep a dangling escape visible so an unfinished FROM fails parsing.
        yield continued + "\\"


def _from_images(dockerfile: str) -> Iterator[str]:
    for instruction in _logical_instructions(dockerfile):
        if instruction.split(maxsplit=1)[0].upper() != "FROM":
            continue
        match = FROM_IMAGE.fullmatch(instruction)
        if match is None:
            raise AssertionError(f"unsupported FROM syntax: {instruction!r}")
        yield match["image"]


def check_python_images(dockerfile: str, pinned_version: str) -> None:
    """Raise AssertionError for invalid FROM syntax or an unpinned Python tag."""
    images = [image for image in _from_images(dockerfile) if PYTHON_IMAGE.match(image)]
    if not images:
        raise AssertionError("docker/python.Dockerfile contains no Python FROM image")
    for image in images:
        tag = image.partition("@")[0].partition(":")[2]
        version = PATCH_VERSION.match(tag)
        if version is None or version[1] != pinned_version:
            raise AssertionError(
                f"docker/python.Dockerfile: FROM {image} must use Python "
                f"{pinned_version} from .python-version"
            )


def test_python_images_match_repository_pin() -> None:
    """Check every Python stage in the repository Dockerfile."""
    dockerfile = (ROOT / "docker/python.Dockerfile").read_text(encoding="utf-8")
    pinned_version = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    check_python_images(dockerfile, pinned_version)


class TestPythonImageParser(unittest.TestCase):
    """Exercise Python FROM parsing with in-memory Dockerfile contents."""

    def test_matching_tags_with_flags_and_digest(self) -> None:
        """Accept matching Python stages and skip unrelated base images."""
        check_python_images(
            "FROM --platform=$BUILDPLATFORM python:3.14.10-slim@sha256:abc AS build\n"
            "FROM scratch AS assets\n"
            "from docker.io/library/python:3.14.10 AS runner\n",
            "3.14.10",
        )

    def test_later_stage_with_mismatched_tag_fails(self) -> None:
        """Reject a partial update even when the first Python stage matches."""
        with self.assertRaisesRegex(
            AssertionError, r"FROM python:3\.14\.11-slim must use Python 3\.14\.10"
        ):
            check_python_images(
                "FROM python:3.14.10-slim AS build\n"
                "FROM python:3.14.11-slim AS runner\n",
                "3.14.10",
            )

    def test_continued_mismatched_builder_fails_with_matching_runner(self) -> None:
        """Reject a mismatched builder split across physical lines."""
        with self.assertRaisesRegex(
            AssertionError, r"FROM python:3\.14\.11-slim must use Python 3\.14\.10"
        ):
            check_python_images(
                "FROM \\\n"
                "    python:3.14.11-slim AS builder\n"
                "FROM python:3.14.10-slim AS runner\n",
                "3.14.10",
            )

    def test_continued_matching_stages_pass(self) -> None:
        """Accept continuations in the image token and around the platform flag."""
        check_python_images(
            "FROM --platform=$BUILDPLATFORM \\ \t\n"
            "    # The builder follows the build platform.\n"
            "\n"
            "    python:3.14.10-slim AS builder\n"
            "FROM python:3.14.\\\n"
            "10-slim AS runner\n",
            "3.14.10",
        )

    def test_escape_directive_fails(self) -> None:
        """Reject an explicit escape directive even when the Python tag matches."""
        with self.assertRaisesRegex(
            AssertionError, "unsupported FROM syntax: escape directive"
        ):
            check_python_images("# EsCaPe = `\nFROM python:3.14.10\n", "3.14.10")

    def test_unparseable_from_fails_with_matching_runner(self) -> None:
        """Reject malformed instructions and unresolved image references."""
        invalid_instructions = ("FROM", "FROM --platform=linux/amd64", "FROM ${IMAGE}")
        for instruction in invalid_instructions:
            with (
                self.subTest(instruction=instruction),
                self.assertRaisesRegex(AssertionError, "unsupported FROM syntax"),
            ):
                check_python_images(f"{instruction}\nFROM python:3.14.10\n", "3.14.10")

    def test_missing_from_fails(self) -> None:
        """Require a Python FROM instruction and ignore comments."""
        with self.assertRaisesRegex(AssertionError, "no Python FROM image"):
            check_python_images("# FROM python:3.14.10\nRUN true\n", "3.14.10")
