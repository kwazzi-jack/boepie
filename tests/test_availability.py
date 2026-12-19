"""The server without part of the stack: it starts, lists every tool, and refuses.

A package is hidden by putting None in `sys.modules`, which makes both
`import` and `importlib.util.find_spec` report it missing while its
distribution metadata stays - so these tests also pin that availability is
decided by the module, not by the metadata. They run in the CI job without
the stack as well, where the packages really are missing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastmcp import Client

from boepie.runtime.availability import RequiredPackage, ToolGroup
from boepie.server import create_server

STIMELA_TOOLS = (
    "list_cabs",
    "get_cab_docs",
    "get_cab_schema",
    "get_cab_params",
    "list_recipes",
    "get_recipe_docs",
    "validate_recipe",
    "run_recipe",
)
MEASUREMENT_SET_TOOLS = ("get_ms_summary", "get_ms_info", "get_ms_fields")
# get_runtime_status belongs to no group: it answers whatever is missing.
EVERY_TOOL = {*STIMELA_TOOLS, *MEASUREMENT_SET_TOOLS, "get_runtime_status"}


def _hide(monkeypatch: pytest.MonkeyPatch, *modules: str) -> None:
    for module in modules:
        monkeypatch.setitem(sys.modules, module, None)


async def _call(tool: str, arguments: dict[str, object]) -> str:
    async with Client(create_server()) as client:
        result = await client.call_tool(tool, arguments, raise_on_error=False)
    return "\n".join(str(getattr(block, "text", block)) for block in result.content)


async def _descriptions() -> dict[str, str]:
    async with Client(create_server()) as client:
        return {tool.name: tool.description or "" for tool in await client.list_tools()}


async def test_the_server_lists_every_tool_whatever_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hide(monkeypatch, "casacore", "stimela", "scabha")

    assert set(await _descriptions()) == EVERY_TOOL


@pytest.mark.parametrize("tool", MEASUREMENT_SET_TOOLS)
async def test_without_casacore_a_measurement_set_tool_refuses_and_says_how_to_fix_it(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    _hide(monkeypatch, "casacore")

    text = await _call(tool, {"ms_path": "anything.ms"})

    # "python-casacore is", or "python-casacore and numpy are" where the CI
    # job without the stack has no numpy either.
    assert "python-casacore" in text and "not installed" in text
    assert sys.prefix in text
    assert "uv add python-casacore" in text
    for other in MEASUREMENT_SET_TOOLS:
        assert other in text


@pytest.mark.parametrize("tool", STIMELA_TOOLS)
async def test_without_stimela_a_stimela_tool_refuses_and_says_how_to_fix_it(
    monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    _hide(monkeypatch, "stimela")

    text = await _call(tool, {"pattern": "*"})

    assert "stimela" in text and "not installed" in text
    assert "uv add" in text and "stimela" in text
    for other in STIMELA_TOOLS:
        assert other in text


async def test_an_unavailable_tool_says_so_where_the_agent_first_reads_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hide(monkeypatch, "casacore")

    description = (await _descriptions())["get_ms_summary"]

    assert description.startswith("Unavailable here: python-casacore")


async def test_every_missing_package_of_a_group_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hide(monkeypatch, "casacore", "numpy")

    text = await _call("get_ms_info", {})

    # The phrase, not the names alone: the install command names both too.
    assert "python-casacore and numpy are not installed" in text


async def test_a_package_that_is_present_but_fails_to_import_is_refused_with_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "boepie_test_broken_tools.py").write_text(
        'raise ImportError("cannot import name Parameter from scabha.cargo")\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    group = ToolGroup(
        name="broken",
        modules=("boepie_test_broken_tools",),
        tools=("broken_tool",),
        packages=(RequiredPackage(import_name="json", distribution="json"),),
        install_command="uv add json",
    )

    try:
        server = create_server(groups=(group,))
    except ImportError as error:
        pytest.fail(f"create_server raised {error!r} rather than refusing")
    async with Client(server) as client:
        result = await client.call_tool("broken_tool", {}, raise_on_error=False)
    text = "\n".join(str(getattr(block, "text", block)) for block in result.content)

    assert "cannot import name Parameter from scabha.cargo" in text
    assert "boepie_test_broken_tools" in text


@pytest.mark.parametrize("hidden", ["casacore", "stimela", "scabha", "numpy"])
def test_the_server_builds_in_a_fresh_interpreter_without_a_package(hidden: str) -> None:
    """A fresh interpreter, because this one has the domain modules imported.

    In-process, a top-level `import boepie.stimela...` in the server would
    find the module already in `sys.modules` and succeed with the package
    hidden; only a new process sees the import fail.
    """
    program = (
        f"import sys; sys.modules[{hidden!r}] = None\n"
        "from boepie.server import create_server\n"
        "create_server()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr[-2000:]


def _reply_to(process: subprocess.Popen[str], request_id: int) -> dict[str, object]:
    """Read stdout lines until the reply carrying `request_id`."""
    assert process.stdout is not None
    for line in process.stdout:
        message = json.loads(line)
        if message.get("id") == request_id:
            return dict(message)
    raise AssertionError(f"the server closed stdout before replying to request {request_id}")


def test_serve_answers_tools_list_as_a_real_process() -> None:
    """The real process, so a top-level import of a missing package cannot hide.

    In the CI job without the stack this is the case that crashed before
    step2a; with the stack it checks the same eleven names arrive. stdin
    stays open until the reply has arrived, as a client keeps it: closed
    early, the server shuts down and may drop a request still in flight.
    """
    environment = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PATH": os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"]),
    }
    with subprocess.Popen(
        [sys.executable, "-m", "boepie", "serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        encoding="utf-8",
        env=environment,
    ) as process:
        assert process.stdin is not None
        try:
            for message in (
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"},
                    },
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            ):
                process.stdin.write(json.dumps(message) + "\n")
                process.stdin.flush()
            reply = _reply_to(process, 2)
        finally:
            process.stdin.close()
            process.wait(timeout=60)

    result = reply["result"]
    assert isinstance(result, dict)
    assert {tool["name"] for tool in result["tools"]} == EVERY_TOOL
