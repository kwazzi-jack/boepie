"""What an agent and a person can reach: the server's tools and the CLI's commands.

Both are exact sets rather than containment checks. A tool or command left
behind by the knowledge split fails them, and so does one lost by accident -
containment would see neither a superset nor, for the CLI, a rename.
"""

from __future__ import annotations

from click.testing import CliRunner
from fastmcp import Client

from boepie.cli import cli
from boepie.server import create_server

STIMELA_TOOLS = {
    "list_cabs",
    "get_cab_schema",
    "get_cab_docs",
    "get_cab_params",
    "list_recipes",
    "get_recipe_docs",
    "validate_recipe",
    "run_recipe",
    "get_ms_summary",
    "get_ms_info",
    "get_ms_fields",
}


async def test_the_server_lists_exactly_the_stimela_and_measurement_set_tools() -> None:
    async with Client(create_server()) as client:
        listed = {tool.name for tool in await client.list_tools()}
    assert listed == STIMELA_TOOLS


def test_the_command_line_offers_exactly_serve_register_and_config() -> None:
    assert set(cli.commands) == {"serve", "register", "config"}


def test_help_runs() -> None:
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0, result.output
