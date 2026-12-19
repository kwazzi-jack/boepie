"""The MCP server: boepie's stimela and MeasurementSet tools.

Every tool is always listed. A group whose packages this interpreter cannot
import, or whose module fails to import, is served by `UnavailableTool`s
that answer with a refusal - so the server starts in any environment, and
one missing package disables only the tools that need it.
"""

from __future__ import annotations

import functools
import importlib
import sys
from collections.abc import Callable, Sequence
from typing import Any, assert_never

from fastmcp import FastMCP
from fastmcp.tools import Tool
from fastmcp.tools.base import ToolResult
from mcp.types import TextContent

from boepie import __version__
from boepie.instructions import instructions_for
from boepie.kennis_pack import read_kennis_holding
from boepie.runtime.availability import (
    TOOL_GROUPS,
    GroupBroken,
    GroupMissing,
    GroupOutcome,
    GroupReady,
    ToolGroup,
    missing_packages,
)
from boepie.runtime.compatibility import (
    ProblemMatch,
    advice_text,
    matching_problems,
    unexpected_prereleases,
)
from boepie.runtime.refusals import ImportFailed, PackageMissing, Refusal, refusal_text
from boepie.runtime.status import status_report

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


def assess_group(group: ToolGroup) -> GroupOutcome:
    """Whether the group's tools can run here, importing its modules only if they can.

    `boepie doctor` calls this as well, so the command and the server judge
    an environment the same way.
    """
    missing = missing_packages(group)
    if missing:
        return GroupMissing(missing=missing)
    found: dict[str, Callable[..., Any]] = {}
    for module_name in group.modules:
        try:
            module = importlib.import_module(module_name)
        except ImportError as error:
            return GroupBroken(module=module_name, error=str(error))
        for tool in group.tools:
            if tool not in found and callable(function := getattr(module, tool, None)):
                found[tool] = function
    return GroupReady(functions=tuple((tool, found[tool]) for tool in group.tools))


def _refusal(tool: str, group: ToolGroup, outcome: GroupMissing | GroupBroken) -> Refusal:
    match outcome:
        case GroupMissing(missing=missing):
            return PackageMissing(tool=tool, group=group, missing=missing, environment=sys.prefix)
        case GroupBroken(module=module, error=error):
            return ImportFailed(
                tool=tool, group=group, module=module, error=error, environment=sys.prefix
            )
        case _:
            assert_never(outcome)


def _advised[**Parameters](
    function: Callable[Parameters, object], advice: str
) -> Callable[Parameters, str]:
    """The tool, answering as before and then giving the advice.

    `functools.wraps` keeps `__wrapped__`, so fastmcp reads the parameters
    from the tool itself. Every tool function returns `str`.
    """

    @functools.wraps(function)
    def advised(*args: Parameters.args, **kwargs: Parameters.kwargs) -> str:
        return f"{function(*args, **kwargs)}\n\n{advice}"

    return advised


def _register(
    server: FastMCP, group: ToolGroup, outcome: GroupOutcome, matches: Sequence[ProblemMatch]
) -> None:
    if isinstance(outcome, GroupReady):
        advice = advice_text([match for match in matches if match.problem.group == group.name])
        for _, function in outcome.functions:
            server.tool(_advised(function, advice) if advice else function)
        return
    for tool in group.tools:
        server.add_tool(_unavailable(_refusal(tool, group, outcome)))


def create_server(
    groups: Sequence[ToolGroup] = TOOL_GROUPS, matches: Sequence[ProblemMatch] | None = None
) -> FastMCP:
    """The server, with its instructions read from what kennis holds now.

    Read once, here, rather than per call: a client reads `instructions`
    once, when it connects, so a pack added later is reflected at the next
    server start - the same bargain kennis makes for its own block.
    """
    holding = read_kennis_holding()
    # Without `version`, fastmcp reports its own version as the server's.
    server = FastMCP("boepie", instructions=instructions_for(holding), version=__version__)
    assessed = tuple((group, assess_group(group)) for group in groups)
    known = matching_problems() if matches is None else tuple(matches)
    for group, outcome in assessed:
        _register(server, group, outcome, known)

    def get_runtime_status() -> str:
        """Report the environment boepie runs in and which of its tools can answer.

        Gives boepie's version, the Python interpreter and its environment
        (the project's virtual environment), each scientific package's
        version or that it is missing, each tool group as available or
        unavailable with the command that fixes it, and what kennis holds.
        Call it when a tool answers "Unavailable here", or before relying on
        a tool in an environment you have not checked.
        """
        return status_report(assessed, holding, known, prereleases=unexpected_prereleases())

    server.tool(get_runtime_status)
    return server
