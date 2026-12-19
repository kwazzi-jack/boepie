"""The advice wrapper on the real stimela tools: same parameters, same answer, then the advice."""

from __future__ import annotations

from fastmcp import Client

from boepie.runtime.compatibility import (
    KNOWN_PROBLEMS,
    FromIndex,
    InstalledPackage,
    matching_problems,
)
from boepie.server import create_server


async def test_advised_stimela_tools_keep_their_parameters_and_answers() -> None:
    released = {
        problem.distribution: InstalledPackage(
            problem.distribution, problem.versions[0], FromIndex()
        )
        for problem in KNOWN_PROBLEMS
    }
    matches = matching_problems(released.get)
    assert matches

    async with Client(create_server(matches=())) as client:
        plain = {
            tool.name: (tool.description, tool.input_schema) for tool in await client.list_tools()
        }
        plain_answer = await client.call_tool("list_cabs", {"pattern": "wsclean*"})
    async with Client(create_server(matches=matches)) as client:
        advised = {
            tool.name: (tool.description, tool.input_schema) for tool in await client.list_tools()
        }
        answer = await client.call_tool("list_cabs", {"pattern": "wsclean*"})

    assert advised == plain
    plain_text = str(getattr(plain_answer.content[0], "text", ""))
    text = str(getattr(answer.content[0], "text", ""))
    assert text.startswith(plain_text)
    assert "Known problem: scabha 2.2.0rc4" in text
    assert "Known problem: cult-cargo 0.3.0rc0" in text
