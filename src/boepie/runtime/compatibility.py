"""Known upstream problems with the stack, matched against how it is installed.

A hard-coded table, because the problems are upstream and specific. A match
is advice attached to an answer, never a refusal: the stack is the
workspace's, and this table may be out of date in either direction. Each
entry names the upstream event that retires it.

An entry matches only a distribution installed from a package index. A fork
installed from git can carry the very version string of the broken release
- kwazzi-jack/scabha calls itself 2.2.0rc4, as the release does (#42) - so
the install source, read from PEP 610's `direct_url.json`, is what tells
them apart. A git or local install is outside the table: its version says
nothing about which commit it holds.

A global module: it reads distribution metadata and imports no package it
describes.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution, distributions
from typing import assert_never

from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from boepie.runtime.availability import EXPECTED_PRERELEASES, STIMELA


@dataclass(frozen=True)
class FromIndex:
    """Installed from a package index: no `direct_url.json`."""


@dataclass(frozen=True)
class FromGit:
    url: str
    commit: str


@dataclass(frozen=True)
class FromDirectory:
    url: str
    editable: bool


@dataclass(frozen=True)
class FromOtherUrl:
    """An archive URL, or a `direct_url.json` this module cannot read."""

    url: str


type InstalledSource = FromIndex | FromGit | FromDirectory | FromOtherUrl


@dataclass(frozen=True)
class InstalledPackage:
    distribution: str
    version: str
    source: InstalledSource


def _source_from(direct_url: str | None) -> InstalledSource:
    if direct_url is None:
        return FromIndex()
    try:
        record = json.loads(direct_url)
    except json.JSONDecodeError:
        return FromOtherUrl(url="(unreadable direct_url.json)")
    url = str(record.get("url", ""))
    vcs_info = record.get("vcs_info")
    if isinstance(vcs_info, dict) and vcs_info.get("vcs") == "git":
        return FromGit(url=url, commit=str(vcs_info.get("commit_id", "")))
    dir_info = record.get("dir_info")
    if isinstance(dir_info, dict):
        return FromDirectory(url=url, editable=bool(dir_info.get("editable", False)))
    return FromOtherUrl(url=url)


def installed_package(name: str) -> InstalledPackage | None:
    """The distribution's version and install source, or None if it is not installed."""
    try:
        found = distribution(name)
    except PackageNotFoundError:
        return None
    return InstalledPackage(
        distribution=name,
        version=found.version,
        source=_source_from(found.read_text("direct_url.json")),
    )


def describe_source(source: InstalledSource) -> str:
    """How a distribution was installed, in words; empty for a package index."""
    match source:
        case FromIndex():
            return ""
        case FromGit(url=url, commit=commit):
            return f"git {url} at {commit[:7]}"
        case FromDirectory(url=url, editable=editable):
            return f"{'editable ' if editable else ''}local directory {url}"
        case FromOtherUrl(url=url):
            return f"url {url}"
        case _:
            assert_never(source)


@dataclass(frozen=True)
class InstalledVersion:
    """One installed distribution's name and version, as its metadata gives them."""

    name: str
    version: str


def _installed_versions() -> list[InstalledVersion]:
    return [
        InstalledVersion(name=found.metadata["Name"] or "", version=found.version)
        for found in distributions()
    ]


def unexpected_prereleases(
    installed: Iterable[InstalledVersion] | None = None,
) -> list[InstalledVersion]:
    """Installed pre-releases that no install command of boepie's asks for (GitHub #20).

    A pre-release is what PEP 440 calls one (`a`, `b`, `rc` or `.dev`), read
    with `packaging`. A version that does not parse is not reported: it says
    nothing either way. Sorted by name, so the report is stable.
    """
    expected = {canonicalize_name(name) for name in EXPECTED_PRERELEASES}
    found: list[InstalledVersion] = []
    for package in _installed_versions() if installed is None else installed:
        if canonicalize_name(package.name) in expected:
            continue
        try:
            if Version(package.version).is_prerelease:
                found.append(package)
        except InvalidVersion:
            continue
    return sorted(found, key=lambda package: canonicalize_name(package.name))


def prerelease_advice(prereleases: Sequence[InstalledVersion]) -> str:
    """The report's lines for unexpected pre-releases, ending with how to leave them."""
    if not prereleases:
        return "none beyond those boepie's install commands ask for"
    upgrades = " ".join(
        f"--upgrade-package {canonicalize_name(package.name)}" for package in prereleases
    )
    return "\n".join(
        [
            *(f"{package.name}: {package.version}" for package in prereleases),
            "Nothing boepie recommends installs these. uv keeps a locked version "
            "until it is upgraded, so return them to their latest releases with "
            f"`uv lock {upgrades}`, then `uv sync`. "
            'A `prerelease = "allow"` under `[tool.uv]` in the workspace\'s '
            "pyproject.toml brings them back; remove it first if it is there.",
        ]
    )


@dataclass(frozen=True)
class KnownProblem:
    group: str
    distribution: str
    versions: tuple[str, ...]
    problem: str
    fix: str
    retired_when: str


@dataclass(frozen=True)
class ProblemMatch:
    problem: KnownProblem
    package: InstalledPackage


_FORKS_FIX = (
    f"install both fixed forks with `{STIMELA.install_command}`, then restart the MCP server."
)

# Measured 2026-12-11 (sketch step2c): stimela 2.2.0rc1 with each of scabha
# {2.2.0rc4 from PyPI, fork 43af1f1} x cult-cargo {0.3.0rc0 from PyPI, fork
# 875f3bc}. Only fork with fork loads cult-cargo (64 of 64 cabs); every
# other pair fails with the error quoted below. Rows for older scabha
# releases are left out because they were not measured.
KNOWN_PROBLEMS: tuple[KnownProblem, ...] = (
    KnownProblem(
        group=STIMELA.name,
        distribution="scabha",
        versions=("2.2.0rc4",),
        problem=(
            "Its check that `_use` opens a mapping runs after the mapping has been "
            "merged with its `_include`, so it rejects cult-cargo's pfb-imaging.yml "
            "(`config error at cabs.pfb.degrid`) and cult-cargo's cabs do not load."
        ),
        fix=_FORKS_FIX,
        retired_when="a scabha release after 2.2.0rc4 carries caracal-pipeline/scabha#45",
    ),
    KnownProblem(
        group=STIMELA.name,
        distribution="cult-cargo",
        versions=("0.3.0rc0",),
        problem=(
            "16 of its `_use` directives, in 13 files, are not at the top of their "
            "mapping, which scabha 2.2.0rc3 and later reject (`config error at "
            "cabs.quartical in quartical.yml`), so none of its cabs load."
        ),
        fix=_FORKS_FIX,
        retired_when=(
            "a cult-cargo release after 0.3.0rc0 moves its `_use` directives "
            "(kwazzi-jack/cult-cargo, branch move-use-statements)"
        ),
    ),
)


def matching_problems(
    lookup: Callable[[str], InstalledPackage | None] = installed_package,
    problems: Sequence[KnownProblem] = KNOWN_PROBLEMS,
) -> tuple[ProblemMatch, ...]:
    """The entries that apply here: installed from an index, at an affected version."""
    matches: list[ProblemMatch] = []
    for problem in problems:
        package = lookup(problem.distribution)
        if (
            package is not None
            and isinstance(package.source, FromIndex)
            and package.version in problem.versions
        ):
            matches.append(ProblemMatch(problem=problem, package=package))
    return tuple(matches)


def advice_text(matches: Sequence[ProblemMatch]) -> str:
    """One line per match - what is installed, what goes wrong, when it ends - then each fix once.

    The entries for scabha and cult-cargo share one fix, the pair of forks;
    printing it per entry would repeat a long command in every answer.
    """
    lines = [
        f"Known problem: {match.package.distribution} {match.package.version} is installed "
        f"from a package index. {match.problem.problem} "
        f"Not needed once {match.problem.retired_when}."
        for match in matches
    ]
    fixes = dict.fromkeys(match.problem.fix for match in matches)
    lines.extend(f"Fix: {fix}" for fix in fixes)
    return "\n".join(lines)
