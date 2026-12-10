"""With the stack installed: a missing package disables only its own group."""

from __future__ import annotations

import sys

import pytest
from fastmcp import Client

from boepie.server import create_server


async def _descriptions() -> dict[str, str]:
    async with Client(create_server()) as client:
        return {tool.name: tool.description or "" for tool in await client.list_tools()}


async def test_with_everything_installed_no_tool_is_unavailable() -> None:
    descriptions = await _descriptions()

    assert [name for name, text in descriptions.items() if text.startswith("Unavailable")] == []


async def test_without_casacore_the_stimela_tools_still_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "casacore", None)

    async with Client(create_server()) as client:
        tools = {tool.name: tool.description or "" for tool in await client.list_tools()}
        result = await client.call_tool("list_cabs", {"pattern": "wsclean*"})
    text = "\n".join(str(getattr(block, "text", block)) for block in result.content)

    assert tools["get_ms_summary"].startswith("Unavailable")
    assert not tools["list_cabs"].startswith("Unavailable")
    assert "wsclean" in text
