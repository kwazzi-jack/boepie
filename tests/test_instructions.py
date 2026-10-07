"""The instructions block: what it may name, for each state of kennis.

The block is read by a model once per session and is the only description
of the server it gets before calling a tool. Naming a tool the server does
not have is a wrong answer, not a cosmetic one, so the checks are on names.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastmcp import Client

from boepie.instructions import instructions_for
from boepie.kennis_pack import PACK_ID, KennisAbsent, KennisHolding, PackHeld, PackNotHeld
from boepie.server import create_server
from tests.test_server_surface import STIMELA_TOOLS

# kennis's tool names, including the ones boepie itself served before the
# split. None may appear unless kennis holds the pack.
KENNIS_TOOLS = {
    "list_corpus",
    "search_notes",
    "search_literature",
    "search_docs",
    "search_context",
    "read_notes",
    "read_literature",
    "read_docs",
    "remember",
}

ROOT = Path("/nonexistent/kennis")
HOLDINGS: list[KennisHolding] = [KennisAbsent(ROOT), PackNotHeld(ROOT), PackHeld(ROOT, "0.3.0")]


def _named_identifiers(text: str) -> set[str]:
    """Every backticked identifier, and every `name(` call written in one."""
    return set(re.findall(r"`([a-z_][a-z0-9_]*)[`(]", text))


@pytest.mark.parametrize("holding", HOLDINGS, ids=lambda holding: type(holding).__name__)
def test_every_stimela_tool_is_described(holding: KennisHolding) -> None:
    assert STIMELA_TOOLS <= _named_identifiers(instructions_for(holding))


@pytest.mark.parametrize("holding", HOLDINGS[:2], ids=lambda holding: type(holding).__name__)
def test_without_the_pack_no_kennis_tool_is_named(holding: KennisHolding) -> None:
    assert not KENNIS_TOOLS & _named_identifiers(instructions_for(holding))


def test_with_the_pack_kennis_tools_are_named_only_after_boepies_own() -> None:
    text = instructions_for(PackHeld(ROOT, "0.3.0"))
    boepie_part, _, kennis_part = text.partition("## Knowledge")

    assert kennis_part, "the held block has no knowledge section"
    assert not KENNIS_TOOLS & _named_identifiers(boepie_part)
    assert {"search_docs", "search_literature", "search_context"} <= _named_identifiers(kennis_part)


@pytest.mark.parametrize("holding", HOLDINGS, ids=lambda holding: type(holding).__name__)
def test_the_old_bundle_is_never_mentioned(holding: KennisHolding) -> None:
    assert ".boepie" not in instructions_for(holding)


def test_the_three_cases_read_differently() -> None:
    texts = {instructions_for(holding) for holding in HOLDINGS}
    assert len(texts) == 3


def test_the_held_version_is_stated() -> None:
    assert "0.3.0" in instructions_for(PackHeld(ROOT, "0.3.0"))


def test_the_block_is_ascii() -> None:
    for holding in HOLDINGS:
        assert instructions_for(holding).isascii()


# ---------------------------------------------------------------------------
# Through a client: the server is built from the store as it is now
# ---------------------------------------------------------------------------


async def _served_instructions() -> str:
    async with Client(create_server()) as client:
        instructions = client.initialize_result.instructions
    assert instructions is not None
    return instructions


async def test_a_client_is_told_kennis_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KENNIS_CORPUS_ROOT", str(tmp_path / "nothing"))

    served = await _served_instructions()

    assert served == instructions_for(KennisAbsent(tmp_path / "nothing"))


async def test_a_client_is_told_the_pack_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "corpus"
    (root / ".git").mkdir(parents=True)
    (root / "packs" / PACK_ID).mkdir(parents=True)
    (root / "packs" / PACK_ID / "state.json").write_text(
        json.dumps({"pack_id": PACK_ID, "pack_version": "0.3.0"}), encoding="utf-8"
    )
    monkeypatch.setenv("KENNIS_CORPUS_ROOT", str(root))

    served = await _served_instructions()

    assert served == instructions_for(PackHeld(root, "0.3.0"))
