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
from boepie.runtime.availability import MEASUREMENT_SET, RequiredPackage
from boepie.runtime.refusals import ImportFailed, PackageMissing, Refusal, refusal_text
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


# Tool and argument names boepie served before step 3b (#26, #23). A model
# told to call one calls a tool, or passes an argument, that is not there.
REMOVED_BOEPIE_NAMES = {
    "get_cab_docs",
    "get_cab_schema",
    "get_cab_params",
    "get_recipe_docs",
    "get_ms_summary",
    "get_ms_info",
    "get_ms_fields",
    "get_runtime_status",
    "recipe_path",
    "recipe_name",
    "yaml_content",
    "ms_path",
    "ms_paths",
    "cab_name",
}


@pytest.mark.parametrize("holding", HOLDINGS, ids=lambda holding: type(holding).__name__)
def test_no_case_names_a_tool_or_argument_boepie_no_longer_has(holding: KennisHolding) -> None:
    text = instructions_for(holding)
    named = {name for name in REMOVED_BOEPIE_NAMES if re.search(rf"\b{name}\b", text)}
    assert not named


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
    assert "kennis context" not in held


def test_with_the_pack_the_agent_is_told_to_search_the_guides_by_their_owner() -> None:
    """kennis 0.15 filters by owner; the guides are owned by `pack:<id>`, and
    the user's own notes may be filed in the same folder (concern #38)."""
    held = instructions_for(PackHeld("0.3.0"))
    assert f'owners=["pack:{PACK_ID}"]' in held


REFUSALS: list[Refusal] = [
    PackageMissing(
        "ms_info", MEASUREMENT_SET, (RequiredPackage("casacore", "python-casacore"),), "/env"
    ),
    ImportFailed("ms_info", MEASUREMENT_SET, "boepie.ms.tools", "boom", "/env"),
]


@pytest.mark.parametrize("holding", HOLDINGS, ids=lambda holding: type(holding).__name__)
@pytest.mark.parametrize("refusal", REFUSALS, ids=lambda refusal: type(refusal).__name__)
def test_the_block_names_the_words_every_refusal_opens_with(
    holding: KennisHolding, refusal: Refusal
) -> None:
    """An agent told what a refusal looks like must be able to recognise one."""
    quoted = re.findall(r'answers "([^"]+)"', instructions_for(holding))
    assert quoted, "the block does not say how a refusal reads"
    assert refusal_text(refusal).startswith(quoted[0])


@pytest.mark.parametrize("holding", HOLDINGS, ids=lambda holding: type(holding).__name__)
def test_every_case_points_to_the_runtime_status(holding: KennisHolding) -> None:
    assert "runtime_status" in _named_identifiers(instructions_for(holding))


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
