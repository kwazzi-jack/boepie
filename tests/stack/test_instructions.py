"""The instructions block: what it may name, for each state of kennis.

The block is read by a model once per session and is the only description
of the server it gets before calling a tool. Naming a tool the server does
not have is a wrong answer, not a cosmetic one, so the checks are on names.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastmcp import Client

from boepie.instructions import instructions_for
from boepie.kennis_pack import (
    PACK_ID,
    KennisCannotAnswer,
    KennisHolding,
    KennisNotInstalled,
    PackHeld,
    PackNotHeld,
)
from boepie.server import create_server
from tests.stack.test_server_surface import STIMELA_TOOLS
from tests.test_kennis_pack import LISTING_WITH_THE_PACK, _fake_kennis

# kennis's tools as of kennis 0.14. None may appear unless kennis holds the
# pack.
KENNIS_TOOLS = {"search", "read", "cite", "figure", "list_corpus", "remember", "tag"}

# Tools kennis had before it converged on one `search` and one `read`,
# including the ones boepie served before the split. No case may name one:
# a model told to call it calls a tool that is not there.
REMOVED_KENNIS_TOOLS = {
    "search_notes",
    "search_literature",
    "search_docs",
    "search_context",
    "read_notes",
    "read_literature",
    "read_docs",
}

HOLDINGS: list[KennisHolding] = [
    KennisNotInstalled(),
    KennisCannotAnswer("error: there is no kennis corpus at /x"),
    PackNotHeld(),
    PackHeld("0.3.0"),
]
NOT_HELD = HOLDINGS[:3]


def _named_identifiers(text: str) -> set[str]:
    """Every backticked identifier, and every `name(` call written in one."""
    return set(re.findall(r"`([a-z_][a-z0-9_]*)[`(]", text))


def _kennis_tools_mentioned(text: str) -> set[str]:
    """Every kennis tool the text names, backticked or not.

    A model told to use `search_docs` without backticks still calls it. Bare
    words are matched only for names with an underscore: `remember` is also
    an English word.
    """
    names = KENNIS_TOOLS | REMOVED_KENNIS_TOOLS
    bare = {name for name in names if "_" in name and re.search(rf"\b{name}\b", text)}
    return bare | (names & _named_identifiers(text))


@pytest.mark.parametrize("holding", HOLDINGS, ids=lambda holding: type(holding).__name__)
def test_every_stimela_tool_is_described(holding: KennisHolding) -> None:
    assert _named_identifiers(instructions_for(holding)) >= STIMELA_TOOLS


@pytest.mark.parametrize("holding", NOT_HELD, ids=lambda holding: type(holding).__name__)
def test_without_the_pack_no_kennis_tool_is_named(holding: KennisHolding) -> None:
    assert not _kennis_tools_mentioned(instructions_for(holding))


def test_with_the_pack_kennis_tools_are_named_only_after_boepies_own() -> None:
    text = instructions_for(PackHeld("0.3.0"))
    boepie_part, _, kennis_part = text.partition("## Knowledge")

    assert kennis_part, "the held block has no knowledge section"
    assert not _kennis_tools_mentioned(boepie_part)
    assert "search" in _named_identifiers(kennis_part)


@pytest.mark.parametrize("holding", HOLDINGS, ids=lambda holding: type(holding).__name__)
def test_no_case_names_a_tool_kennis_no_longer_has(holding: KennisHolding) -> None:
    assert not _kennis_tools_mentioned(instructions_for(holding)) & REMOVED_KENNIS_TOOLS


def test_with_the_pack_the_guides_are_placed_in_notes_under_its_id() -> None:
    """The guides are machine-wide notes; kennis's listing names the pack
    but not where its guides are filed."""
    held = instructions_for(PackHeld("0.3.0"))
    assert "`notes`" in held
    assert f"`{PACK_ID}`" in held
    assert "kennis context" not in held


@pytest.mark.parametrize("holding", HOLDINGS, ids=lambda holding: type(holding).__name__)
def test_the_old_bundle_is_never_mentioned(holding: KennisHolding) -> None:
    assert ".boepie" not in instructions_for(holding)


def test_held_not_held_and_no_kennis_read_differently() -> None:
    """Not installed and unable to answer are one case for the model: in
    both, nothing can be searched. The reason is for the status report."""
    texts = {instructions_for(holding) for holding in HOLDINGS}
    assert len(texts) == 3
    assert instructions_for(HOLDINGS[0]) == instructions_for(HOLDINGS[1])


def test_the_held_version_is_stated() -> None:
    assert "0.3.0" in instructions_for(PackHeld("0.3.0"))


def test_the_block_is_ascii() -> None:
    for holding in HOLDINGS:
        assert instructions_for(holding).isascii()


# ---------------------------------------------------------------------------
# Through a client: the server is built from the store as it is now
# ---------------------------------------------------------------------------


async def _served_instructions() -> str:
    async with Client(create_server()) as client:
        # Era-neutral: under fastmcp 4 a client may negotiate the modern
        # `server/discover` era, which has no InitializeResult at all.
        instructions = client.instructions
    assert instructions is not None
    return instructions


async def test_a_client_is_told_there_is_no_kennis() -> None:
    served = await _served_instructions()

    assert served == instructions_for(KennisNotInstalled())


async def test_a_client_is_told_the_pack_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=LISTING_WITH_THE_PACK)

    served = await _served_instructions()

    assert served == instructions_for(PackHeld("0.3.0"))
