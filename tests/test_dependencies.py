"""What boepie declares, read from `pyproject.toml`.

boepie declares no scientific package: the workspace supplies the stack,
and boepie checks it at runtime. The `stack` group exists so boepie's own
tests have one.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import tomlkit
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
STACK = {"stimela", "scabha", "cult-cargo", "python-casacore", "numpy", "dask-ms"}


def _names(requirements: list[str]) -> set[str]:
    return {
        re.split(r"[\s<>=!~;\[]", requirement, maxsplit=1)[0].lower()
        for requirement in requirements
    }


def _project() -> dict[str, object]:
    return tomlkit.parse(PYPROJECT.read_text(encoding="utf-8")).unwrap()


def test_no_scientific_package_is_a_runtime_dependency() -> None:
    project = _project()["project"]
    assert isinstance(project, dict)
    declared = _names(project["dependencies"])

    assert declared, "read no dependencies at all"
    assert not STACK & declared


def test_the_stack_group_holds_the_whole_stack() -> None:
    groups = _project()["dependency-groups"]
    assert isinstance(groups, dict)

    assert _names(groups["stack"]) == STACK


def test_the_stack_is_installed_for_development_by_default() -> None:
    tool = _project()["tool"]
    assert isinstance(tool, dict)

    assert set(tool["uv"]["default-groups"]) == {"dev", "stack"}


def test_fastmcp_is_the_fourth_major_version() -> None:
    project = _project()["project"]
    assert isinstance(project, dict)
    (fastmcp,) = [
        requirement for requirement in project["dependencies"] if requirement.startswith("fastmcp")
    ]

    assert fastmcp.replace(" ", "") == "fastmcp>=4.0.10,<5"


def test_scabha_and_cult_cargo_stay_pinned_to_the_fixed_branches() -> None:
    """`uv remove` deletes a package's `[tool.uv.sources]` entry, and the
    comment above it, without saying so; the next lock then resolves the
    PyPI releases, which lack both fixes. This was seen on 2026-10-07 while
    moving the stack into its group."""
    tool = _project()["tool"]
    assert isinstance(tool, dict)
    sources = tool["uv"]["sources"]

    assert sources["scabha"]["rev"] == "43af1f135b244a40dd52b7176c314f46a4535deb"
    assert sources["cult-cargo"]["rev"] == "875f3bc5ec998d1a179722e9cac42f63c95ffcf7"


def test_the_build_backend_admits_the_uv_that_builds_it() -> None:
    """`uv build` warns when its own version is outside `uv_build`'s range,
    and the range was copied once from a uv long since replaced."""
    build_system = _project()["build-system"]
    assert isinstance(build_system, dict)
    (backend,) = [
        requirement
        for requirement in build_system["requires"]
        if requirement.startswith("uv_build")
    ]
    uv_version = subprocess.run(
        ["uv", "--version"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    ).stdout.split()[1]

    assert Requirement(backend).specifier.contains(uv_version), (backend, uv_version)
