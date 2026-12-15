"""The package version and the project metadata agree."""

import re
from pathlib import Path

import rdagent


def test_version_matches_pyproject():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "([^"]+)"', text, re.MULTILINE).group(1) == rdagent.__version__
