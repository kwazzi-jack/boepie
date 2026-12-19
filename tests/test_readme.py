"""The README is boepie's PyPI page: it must describe what the package has now."""

from __future__ import annotations

import re
from pathlib import Path

from click.testing import CliRunner
from fastmcp import Client

from boepie import __version__, cli
from boepie.runtime.availability import TOOL_GROUPS
from boepie.server import create_server

README = (Path(__file__).resolve().parents[1] / "README.md").read_text()


def test_the_readme_names_every_command() -> None:
    commands = set(cli.cli.commands)
    assert commands
    for command in commands:
        assert re.search(rf"boepie {command}\b", README), f"`boepie {command}` is not in the README"


def test_the_readme_names_every_tool() -> None:
    tools = {tool for group in TOOL_GROUPS for tool in group.tools} | {"get_runtime_status"}
    for tool in tools:
        assert f"`{tool}`" in README, f"`{tool}` is not in the README"


def test_the_help_says_what_boepie_is_now() -> None:
    result = CliRunner().invoke(cli.cli, ["--help"])

    assert "radio interferometry data reduction" in result.output
    assert "pipeline creation" not in result.output


async def test_the_server_reports_boepie_s_version_not_fastmcp_s() -> None:
    async with Client(create_server()) as client:
        server_info = client.server_info
        assert server_info is not None
        version = server_info.version

    assert version == __version__


def test_the_version_is_the_installed_distribution_s() -> None:
    """A version written in the source stays behind when `cz bump` raises pyproject's."""
    from importlib.metadata import version

    assert __version__ == version("boepie")
