"""The MCP server: boepie's stimela and MeasurementSet tools.

Every tool is always listed. A group whose packages this interpreter cannot
import, or whose module fails to import, is served by `UnavailableTool`s
that answer with a refusal - so the server starts in any environment, and
one missing package disables only the tools that need it.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Sequence
from typing import Any

from fastmcp import FastMCP
from fastmcp.tools import Tool
from fastmcp.tools.base import ToolResult
from mcp.types import TextContent

from boepie.availability import TOOL_GROUPS, ToolGroup, missing_packages
from boepie.instructions import instructions_for
from boepie.kennis_pack import read_kennis_holding
from boepie.refusals import ImportFailed, PackageMissing, Refusal, refusal_text

# Any object: a call made with the real tool's arguments must reach the
# refusal rather than fail validation against a schema boepie cannot build
# without importing the missing package.
_ANY_ARGUMENTS: dict[str, Any] = {"type": "object", "additionalProperties": True}


class UnavailableTool(Tool):
    """A tool that cannot run here: listed under its own name, answering its refusal."""

    refusal_words: str

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(content=[TextContent(type="text", text=self.refusal_words)])


def _unavailable(refusal: Refusal) -> UnavailableTool:
    words = refusal_text(refusal)
    return UnavailableTool(
        name=refusal.tool,
        description=words,
        parameters=_ANY_ARGUMENTS,
        refusal_words=words,
    )


def _load_tools(group: ToolGroup) -> dict[str, Callable[..., Any]] | ImportFailed:
    """Import the group's modules and find each tool's function in them, in order."""
    found: dict[str, Callable[..., Any]] = {}
    for module_name in group.modules:
        try:
            module = importlib.import_module(module_name)
        except ImportError as error:
            return ImportFailed(
                tool=group.tools[0],
                group=group,
                module=module_name,
                error=str(error),
                environment=sys.prefix,
            )
        for tool in group.tools:
            if tool not in found and callable(function := getattr(module, tool, None)):
                found[tool] = function
    return found


def _register(server: FastMCP, group: ToolGroup) -> None:
    missing = missing_packages(group)
    if missing:
        for tool in group.tools:
            server.add_tool(
                _unavailable(
                    PackageMissing(tool=tool, group=group, missing=missing, environment=sys.prefix)
                )
            )
        return
    loaded = _load_tools(group)
    if isinstance(loaded, ImportFailed):
        for tool in group.tools:
            server.add_tool(
                _unavailable(
                    ImportFailed(
                        tool=tool,
                        group=group,
                        module=loaded.module,
                        error=loaded.error,
                        environment=loaded.environment,
                    )
                )
            )
        return
    for tool in group.tools:
        server.tool(loaded[tool])


def create_server(groups: Sequence[ToolGroup] = TOOL_GROUPS) -> FastMCP:
    """The server, with its instructions read from what kennis holds now.

    Read once, here, rather than per call: a client reads `instructions`
    once, when it connects, so a pack added later is reflected at the next
    server start - the same bargain kennis makes for its own block.
    """
    server = FastMCP("boepie", instructions=instructions_for(read_kennis_holding()))
    for group in groups:
        _register(server, group)
    return server
