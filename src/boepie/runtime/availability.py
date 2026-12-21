"""Which tools need which packages, and whether this environment has them.

boepie declares no scientific package: stimela, scabha, python-casacore,
numpy and dask-ms are the workspace's. So the server checks, before importing anything,
whether each group's packages can be found in the interpreter it runs in,
and registers a refusing tool where they cannot (see `boepie.runtime.refusals`).

The check is `importlib.util.find_spec`, not distribution metadata: a module
hidden from import (`sys.modules[name] = None`) or a package directory
deleted by hand keeps its metadata, and an import would still fail. Only
top-level names are asked, which locates the package without running it.

A global module: it imports no domain package and none of the stack.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RequiredPackage:
    """A package a tool group imports: its import name and its distribution name."""

    import_name: str
    distribution: str


@dataclass(frozen=True)
class ToolGroup:
    """Tools that stand or fall together, because they need the same packages.

    `modules` are searched in order for each tool's function, so a group may
    span modules; they are imported only when every package is present.
    """

    name: str
    modules: tuple[str, ...]
    tools: tuple[str, ...]
    packages: tuple[RequiredPackage, ...]
    install_command: str


STIMELA = ToolGroup(
    name="stimela",
    modules=("boepie.stimela.cabs", "boepie.stimela.recipe"),
    tools=(
        "list_cabs",
        "cab_docs",
        "list_recipes",
        "recipe_docs",
        "validate_recipe",
        "run_recipe",
    ),
    packages=(
        RequiredPackage(import_name="stimela", distribution="stimela"),
        RequiredPackage(import_name="scabha", distribution="scabha"),
    ),
    # Not `uv add stimela`: stable stimela 2.1.4 pins pydantic<2, which boepie
    # cannot run beside. The specifier `>=2.2.0rc1` names a pre-release, and
    # uv's default mode accepts a pre-release for a package whose specifier
    # names one; `--prerelease=allow` would also lock pre-releases of every
    # unrelated package, and a locked version stays after the flag is gone
    # (GitHub #20). cult-cargo is where the cabs come from, and its released
    # 0.3.0rc0 loads under no released scabha (#41), so both are the forks
    # boepie's own `[tool.uv.sources]` pins; a test keeps the two equal.
    # Drop the forks when compatibility.py retires its entries.
    install_command=(
        'uv add "stimela>=2.2.0rc1" '
        '"scabha @ git+https://github.com/kwazzi-jack/scabha.git'
        '@43af1f135b244a40dd52b7176c314f46a4535deb" '
        '"cult-cargo @ git+https://github.com/kwazzi-jack/cult-cargo.git'
        '@875f3bc5ec998d1a179722e9cac42f63c95ffcf7"'
    ),
)

MEASUREMENT_SET = ToolGroup(
    name="measurement_set",
    modules=("boepie.ms.tools",),
    tools=("ms_info", "ms_statistics"),
    packages=(
        RequiredPackage(import_name="casacore", distribution="python-casacore"),
        RequiredPackage(import_name="numpy", distribution="numpy"),
        RequiredPackage(import_name="daskms", distribution="dask-ms"),
        RequiredPackage(import_name="xarray", distribution="xarray"),
    ),
    install_command='uv add python-casacore numpy "dask-ms[xarray]"',
)

TOOL_GROUPS: tuple[ToolGroup, ...] = (STIMELA, MEASUREMENT_SET)


def names_in_words(packages: Sequence[RequiredPackage]) -> str:
    """Distribution names as a sentence lists them: "a", "a and b", "a, b and c"."""
    names = [package.distribution for package in packages]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


# The pre-releases an install command above asks for by name: every one of
# them is a pre-release today (stimela 2.2.0rc1 and the two forks, which call
# themselves 2.2.0rc4 and 0.3.0rc0). The runtime report lists any other
# installed pre-release, since nothing boepie recommends brings one in.
EXPECTED_PRERELEASES: frozenset[str] = frozenset({"stimela", "scabha", "cult-cargo"})


def missing_packages(group: ToolGroup) -> tuple[RequiredPackage, ...]:
    """The group's packages this interpreter cannot import, in declared order."""
    return tuple(
        package
        for package in group.packages
        if importlib.util.find_spec(package.import_name) is None
    )


@dataclass(frozen=True)
class GroupReady:
    """Every package is present and the modules imported: the tools, by name."""

    functions: tuple[tuple[str, Callable[..., Any]], ...]


@dataclass(frozen=True)
class GroupMissing:
    """Packages the interpreter cannot import, so nothing was imported."""

    missing: tuple[RequiredPackage, ...]


@dataclass(frozen=True)
class GroupBroken:
    """The packages are present, but importing `module` raised `error`."""

    module: str
    error: str


type GroupOutcome = GroupReady | GroupMissing | GroupBroken
