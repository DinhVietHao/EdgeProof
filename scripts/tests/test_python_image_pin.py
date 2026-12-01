"""Check that all Python base images use the repository interpreter version."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROM_IMAGE = re.compile(r"^[ \t]*FROM[ \t]+(?:--platform=\S+[ \t]+)?(\S+)", re.I | re.M)
PYTHON_IMAGE = re.compile(r"(?:(?:docker\.io/)?library/|docker\.io/)?python(?=[:@]|$)")
PATCH_VERSION = re.compile(r"(\d+\.\d+\.\d+)(?=[-_@]|$)")


def check_python_images(dockerfile: str, pinned_version: str) -> None:
    """Raise AssertionError if any Python FROM image lacks the pinned X.Y.Z tag."""
    from_images = FROM_IMAGE.findall(dockerfile)
    images = [image for image in from_images if PYTHON_IMAGE.match(image)]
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

    def test_missing_from_fails(self) -> None:
        """Require a Python FROM instruction and ignore comments."""
        with self.assertRaisesRegex(AssertionError, "no Python FROM image"):
            check_python_images("# FROM python:3.14.10\nRUN true\n", "3.14.10")
