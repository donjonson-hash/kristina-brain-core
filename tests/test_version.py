"""A build must not report the version of the previous release."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_package_fallback_and_changelog_name_the_same_version():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    fallback = re.search(r'__version__ = "(.+)"', (ROOT / "src/kristina_brain/_version.py").read_text("utf-8"))
    latest = re.search(r"^## \[(.+?)\]", (ROOT / "CHANGELOG.md").read_text("utf-8"), re.MULTILINE)
    assert fallback and latest
    assert fallback[1] == latest[1] == version
