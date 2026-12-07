#!/usr/bin/env python3
"""Keep EviCortex release metadata consistent and prepare version bumps.

The package version lives in three places that must agree before a release tag is
pushed: ``pyproject.toml``, ``src/evicortex/__init__.py`` and ``CITATION.cff`` (which
GitHub and Zenodo read for citation metadata).

Usage, from the repository root:

    python tools/release.py check                 # versions agree, CITATION.cff is sane
    python tools/release.py check --tag v0.3.0    # ...and match this tag (used by CI)
    python tools/release.py prepare 0.3.0         # bump all three, set today's date
    python tools/release.py prepare 0.3.0 --date 2026-12-08

Standard library only, so it runs before anything is installed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
INIT = ROOT / "src" / "evicortex" / "__init__.py"
CITATION = ROOT / "CITATION.cff"

# PEP 440 public versions, e.g. 0.3.0, 0.3.0a1, 0.3.0rc2, 1.0.0.post1.
VERSION_RE = re.compile(r"^\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?$")
INIT_RE = re.compile(r'^__version__ = "([^"]+)"$', re.MULTILINE)
CFF_VERSION_RE = re.compile(r"^version:\s*\"?([^\"\s]+)\"?\s*$", re.MULTILINE)
CFF_DATE_RE = re.compile(r"^date-released:\s*\"?([^\"\s]+)\"?\s*$", re.MULTILINE)
PYPROJECT_RE = re.compile(r'^(version = ")([^"]+)(")$', re.MULTILINE)
REQUIRED_CFF_KEYS = ("cff-version", "message", "title", "authors", "license", "repository-code")


class MetadataError(Exception):
    """Raised when release metadata is inconsistent."""


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _match(pattern: re.Pattern[str], text: str, where: str) -> str:
    found = pattern.findall(text)
    if len(found) != 1:
        raise MetadataError(f"expected exactly one version entry in {where}, found {len(found)}")
    value = found[0]
    return value if isinstance(value, str) else value[1]


def read_versions() -> dict[str, str]:
    """Return the version recorded in each metadata file."""
    project = tomllib.loads(_read(PYPROJECT))["project"]
    return {
        "pyproject.toml": str(project["version"]),
        "src/evicortex/__init__.py": _match(INIT_RE, _read(INIT), "src/evicortex/__init__.py"),
        "CITATION.cff": _match(CFF_VERSION_RE, _read(CITATION), "CITATION.cff"),
    }


def check(tag: str | None = None) -> str:
    """Validate release metadata and return the agreed version."""
    versions = read_versions()
    distinct = set(versions.values())
    if len(distinct) != 1:
        detail = ", ".join(f"{name}={value}" for name, value in versions.items())
        raise MetadataError(f"version mismatch: {detail}")
    version = distinct.pop()
    if not VERSION_RE.match(version):
        raise MetadataError(f"version {version!r} is not a PEP 440 public version")

    citation = _read(CITATION)
    for key in REQUIRED_CFF_KEYS:
        if not re.search(rf"^{re.escape(key)}:", citation, re.MULTILINE):
            raise MetadataError(f"CITATION.cff is missing required key {key!r}")
    released = _match(CFF_DATE_RE, citation, "CITATION.cff date-released")
    try:
        dt.date.fromisoformat(released)
    except ValueError as exc:
        raise MetadataError(f"CITATION.cff date-released {released!r} is not YYYY-MM-DD") from exc

    if tag is not None and tag != f"v{version}":
        raise MetadataError(f"tag {tag!r} does not match package version 'v{version}'")
    return version


def is_prerelease(version: str) -> bool:
    return re.search(r"(a|b|rc|\.dev)\d+", version) is not None


def _replace_one(pattern: re.Pattern[str], repl: str, text: str, where: str) -> str:
    updated, count = pattern.subn(repl, text, count=1)
    if count != 1:
        raise MetadataError(f"could not update version in {where}")
    return updated


def prepare(version: str, date: str) -> None:
    """Write ``version`` and ``date`` into every metadata file."""
    if not VERSION_RE.match(version):
        raise MetadataError(f"version {version!r} is not a PEP 440 public version")
    dt.date.fromisoformat(date)

    PYPROJECT.write_text(
        _replace_one(PYPROJECT_RE, rf"\g<1>{version}\g<3>", _read(PYPROJECT), "pyproject.toml"),
        encoding="utf-8",
    )
    INIT.write_text(
        _replace_one(INIT_RE, f'__version__ = "{version}"', _read(INIT), "__init__.py"),
        encoding="utf-8",
    )
    citation = _replace_one(CFF_VERSION_RE, f"version: {version}", _read(CITATION), "CITATION.cff")
    citation = _replace_one(CFF_DATE_RE, f'date-released: "{date}"', citation, "CITATION.cff")
    CITATION.write_text(citation, encoding="utf-8")
    check()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    check_cmd = sub.add_parser("check", help="verify release metadata agrees")
    check_cmd.add_argument("--tag", help="release tag that must equal v<version>")
    check_cmd.add_argument("--github-output", help="append prerelease=true|false to this file")
    prep_cmd = sub.add_parser("prepare", help="set a new version everywhere")
    prep_cmd.add_argument("version")
    prep_cmd.add_argument("--date", default=dt.date.today().isoformat(), help="release date, YYYY-MM-DD")
    args = parser.parse_args(argv)

    try:
        if args.command == "check":
            version = check(args.tag)
            prerelease = is_prerelease(version)
            if args.github_output:
                with open(args.github_output, "a", encoding="utf-8") as stream:
                    print(f"prerelease={'true' if prerelease else 'false'}", file=stream)
            print(f"release metadata OK: {version}{' (pre-release)' if prerelease else ''}")
        else:
            prepare(args.version, args.date)
            print(f"prepared {args.version} dated {args.date}; review, commit, then tag v{args.version}")
    except MetadataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
