"""get_runtime_status and boepie doctor: one report on the environment boepie runs in.

Packages are hidden through `sys.modules`, as in `test_availability.py`, so
these run in the CI job without the stack too. Where a test depends on
whether the package is really installed it says which line it expects in
each case.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner
from fastmcp import Client

from boepie import __version__, cli
from boepie.runtime.availability import RequiredPackage, ToolGroup
from boepie.server import create_server


async def _status(server_groups: tuple[ToolGroup, ...] | None = None) -> str:
    server = create_server() if server_groups is None else create_server(groups=server_groups)
    async with Client(server) as client:
        result = await client.call_tool("get_runtime_status", {})
    return "\n".join(str(getattr(block, "text", block)) for block in result.content)


def _line(report: str, key: str) -> str:
    matches = [line for line in report.splitlines() if line.startswith(f"{key}: ")]
    assert len(matches) == 1, f"expected one {key!r} line in:\n{report}"
    return matches[0]


async def test_the_status_tool_is_listed_whatever_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for module in ("casacore", "stimela", "scabha", "numpy"):
        monkeypatch.setitem(sys.modules, module, None)

    async with Client(create_server()) as client:
        names = {tool.name for tool in await client.list_tools()}

    assert "get_runtime_status" in names


async def test_the_report_names_the_environment_boepie_runs_in() -> None:
    report = await _status()

    assert _line(report, "boepie") == f"boepie: {__version__}"
    assert _line(report, "python") == f"python: {platform.python_version()} at {sys.executable}"
    assert _line(report, "environment") == f"environment: {sys.prefix}"


async def test_a_hidden_package_is_reported_and_its_group_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "casacore", None)

    report = await _status()

    # Installed but hidden here, or really absent in the CI job without the stack.
    assert _line(report, "python-casacore") in {
        "python-casacore: not installed",
        f"python-casacore: cannot be imported, although metadata names "
        f"{_metadata_version('python-casacore')}",
    }
    measurement_set = _line(report, "measurement_set tools")
    assert measurement_set.startswith("measurement_set tools: unavailable")
    assert "uv add python-casacore numpy" in measurement_set


def _metadata_version(distribution: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(distribution)
    except PackageNotFoundError:
        return "(none)"


async def test_a_broken_group_is_reported_with_its_import_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "boepie_test_broken_status.py").write_text(
        'raise ImportError("cannot import name Parameter from scabha.cargo")\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    group = ToolGroup(
        name="broken",
        modules=("boepie_test_broken_status",),
        tools=("broken_tool",),
        packages=(RequiredPackage(import_name="json", distribution="json"),),
        install_command="uv add json",
    )

    report = await _status((group,))

    broken = _line(report, "broken tools")
    assert broken.startswith("broken tools: unavailable")
    assert "cannot import name Parameter from scabha.cargo" in broken


async def test_an_available_group_lists_its_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "boepie_test_working_status.py").write_text(
        "def first_tool() -> str:\n    return 'one'\n\n\n"
        "def second_tool() -> str:\n    return 'two'\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    group = ToolGroup(
        name="working",
        modules=("boepie_test_working_status",),
        tools=("first_tool", "second_tool"),
        packages=(RequiredPackage(import_name="json", distribution="json"),),
        install_command="uv add json",
    )

    report = await _status((group,))

    assert _line(report, "working tools") == "working tools: available (first_tool, second_tool)"


def test_doctor_prints_the_report_and_fails_when_a_group_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "casacore", None)

    result = CliRunner().invoke(cli.cli, ["doctor"])

    assert result.exit_code == 1, result.output
    assert _line(result.output, "environment") == f"environment: {sys.prefix}"
    assert _line(result.output, "measurement_set tools").startswith(
        "measurement_set tools: unavailable"
    )
