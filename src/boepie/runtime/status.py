"""The runtime report: what boepie runs in, and which of its tools can answer.

One text, served as the MCP tool `get_runtime_status` and printed by
`boepie doctor`. It is built from the same group outcomes the server
registered its tools from, so the report and the tools cannot disagree.

A global module: it imports no domain package and none of the stack.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import assert_never

from boepie import __version__
from boepie.kennis_pack import (
    PACK_ID,
    KennisCannotAnswer,
    KennisHolding,
    KennisNotInstalled,
    PackHeld,
    PackNotHeld,
)
from boepie.runtime.availability import (
    GroupBroken,
    GroupMissing,
    GroupOutcome,
    GroupReady,
    RequiredPackage,
    ToolGroup,
)
from boepie.runtime.compatibility import (
    KNOWN_PROBLEMS,
    InstalledVersion,
    ProblemMatch,
    advice_text,
    describe_source,
    installed_package,
    prerelease_advice,
)

type AssessedGroups = Sequence[tuple[ToolGroup, GroupOutcome]]


def _package_line(package: RequiredPackage) -> str:
    try:
        metadata_version: str | None = version(package.distribution)
    except PackageNotFoundError:
        metadata_version = None
    importable = importlib.util.find_spec(package.import_name) is not None
    if importable:
        return f"{package.distribution}: {metadata_version or 'installed, version unknown'}" + (
            _source_suffix(package.distribution)
        )
    if metadata_version is None:
        return f"{package.distribution}: not installed"
    return f"{package.distribution}: cannot be imported, although metadata names {metadata_version}"


def _source_suffix(distribution: str) -> str:
    """` (git <url> at <commit>)` for anything not from a package index (#42)."""
    installed = installed_package(distribution)
    source = describe_source(installed.source) if installed is not None else ""
    return f" ({source})" if source else ""


def _library_line(distribution: str) -> str:
    """A distribution the table describes but no group imports, such as cult-cargo."""
    installed = installed_package(distribution)
    if installed is None:
        return f"{distribution}: not installed"
    return f"{distribution}: {installed.version}{_source_suffix(distribution)}"


def _group_line(group: ToolGroup, outcome: GroupOutcome) -> str:
    match outcome:
        case GroupReady(functions=functions):
            return f"{group.name} tools: available ({', '.join(name for name, _ in functions)})"
        case GroupMissing(missing=missing):
            names = " and ".join(package.distribution for package in missing)
            verb = "is" if len(missing) == 1 else "are"
            return (
                f"{group.name} tools: unavailable - {names} {verb} not installed; "
                f"install with `{group.install_command}`, then restart the MCP server"
            )
        case GroupBroken(module=module, error=error):
            return (
                f"{group.name} tools: unavailable - importing {module} failed: {error}; "
                f"check the versions with `uv tree`, then restart the MCP server"
            )
        case _:
            assert_never(outcome)


def _kennis_line(holding: KennisHolding) -> str:
    match holding:
        case PackHeld(version=pack_version):
            return f"kennis: holds {PACK_ID} {pack_version}"
        case PackNotHeld():
            return f"kennis: installed, does not hold {PACK_ID}; run `boepie setup`"
        case KennisCannotAnswer(reason=reason):
            return f"kennis: installed, cannot say what it holds: {reason}"
        case KennisNotInstalled():
            return "kennis: not installed"
        case _:
            assert_never(holding)


def every_group_ready(assessed: AssessedGroups) -> bool:
    """Whether every tool group can answer: `boepie doctor`'s exit status."""
    return all(isinstance(outcome, GroupReady) for _, outcome in assessed)


def status_report(
    assessed: AssessedGroups,
    holding: KennisHolding,
    matches: Sequence[ProblemMatch],
    *,
    prereleases: Sequence[InstalledVersion],
) -> str:
    """The report, as `# title` then `key: value` lines under unkeyed section names."""
    packages: list[RequiredPackage] = []
    for group, _ in assessed:
        packages.extend(package for package in group.packages if package not in packages)
    imported = {package.distribution for package in packages}
    libraries = sorted({problem.distribution for problem in KNOWN_PROBLEMS if assessed} - imported)
    lines = [
        "# boepie runtime",
        f"boepie: {__version__}",
        f"python: {platform.python_version()} at {sys.executable}",
        f"environment: {sys.prefix}",
        "",
        "packages",
        *(_package_line(package) for package in packages),
        *(_library_line(distribution) for distribution in libraries),
        "",
        "tool groups",
        *(_group_line(group, outcome) for group, outcome in assessed),
        "",
        "compatibility",
        advice_text(matches) if matches else "no known problem",
        "",
        "pre-releases",
        prerelease_advice(prereleases),
        "",
        "knowledge",
        _kennis_line(holding),
    ]
    return "\n".join(lines) + "\n"
