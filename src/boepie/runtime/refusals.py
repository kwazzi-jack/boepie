"""Why a tool cannot answer here, as a value, and the words that say so.

A refusal is returned in place of a tool's answer; it never raises, so the
server keeps serving every other tool. Its words name what is missing or
broken, the environment boepie runs in (a project's own virtual
environment, since boepie is registered per project), the command that
fixes it, and the other tools that stand or fall with it.

A global module: it imports no domain package and none of the stack.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

from boepie.runtime.availability import RequiredPackage, ToolGroup


@dataclass(frozen=True)
class PackageMissing:
    """The group's packages cannot be found by the interpreter boepie runs in."""

    tool: str
    group: ToolGroup
    missing: tuple[RequiredPackage, ...]
    environment: str


@dataclass(frozen=True)
class ImportFailed:
    """The packages are present, but importing the group's module raised.

    A broken or conflicting install: a stimela whose scabha is too old to
    provide a name it imports was the case that motivated it.
    """

    tool: str
    group: ToolGroup
    module: str
    error: str
    environment: str


type Refusal = PackageMissing | ImportFailed


def _others(refusal: Refusal) -> str:
    others = [tool for tool in refusal.group.tools if tool != refusal.tool]
    if not others:
        return ""
    return f" Unavailable for the same reason: {', '.join(others)}."


def refusal_text(refusal: Refusal) -> str:
    """The refusal in words, opening with 'Unavailable here:' so a tool list shows it."""
    match refusal:
        case PackageMissing(tool=tool, missing=missing, environment=environment, group=group):
            names = " and ".join(package.distribution for package in missing)
            verb = "is" if len(missing) == 1 else "are"
            return (
                f"Unavailable here: {names} {verb} not installed in the environment boepie "
                f"runs in ({environment}), so {tool} cannot answer. Install into that "
                f"environment with `{group.install_command}`, then restart the MCP server."
                f"{_others(refusal)}"
            )
        case ImportFailed(tool=tool, module=module, error=error, environment=environment):
            return (
                f"Unavailable here: importing {module} failed in the environment boepie "
                f"runs in ({environment}), so {tool} cannot answer: {error}. The packages "
                f"are installed but do not import together; check their versions with "
                f"`uv tree`, then restart the MCP server.{_others(refusal)}"
            )
        case _:
            assert_never(refusal)
