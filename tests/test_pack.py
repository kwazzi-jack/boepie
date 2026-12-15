"""The kennis pack boepie ships: its id, what it may say, and that kennis accepts it.

The pack is data authored with kennis's own commands. These tests hold the
facts boepie relies on and the rule kennis cannot check: no private
library's material ships in it.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from boepie.kennis_pack import PACK_ID, PACK_NAME

PACK_DIRECTORY = Path(__file__).resolve().parents[1] / "src" / "boepie" / "pack"
# Found, not named by PACK_ID, so that an id drifting from the file's is a
# failed comparison rather than a missing file.
(PACK_FILE,) = PACK_DIRECTORY.glob("*.ken.yml")

# Private stimela libraries. Their names may enter the pack only with public
# material about them (a paper, a post, public code), and then this list
# changes with that decision.
PRIVATE_NAMES = re.compile(r"\b(breifast|tron)\b", re.IGNORECASE)

# Tools of the knowledge half boepie deleted; a guide naming one sends an
# agent to a tool that is not there.
REMOVED_TOOLS = re.compile(
    r"\b(read_literature|search_docs|read_docs|search_context|search_notes)\b"
)

# How the guides cite a paper: a citekey alone on a list line under
# `# Citations`, or in backticks.
CITEKEY = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*(?:19|20)\d\d[a-z]?\b")


def _pack() -> dict[str, object]:
    document = yaml.safe_load(PACK_FILE.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _shipped_files() -> list[Path]:
    """Every file the pack's generated block records a digest for."""
    generated = _pack()["generated"]
    assert isinstance(generated, dict)
    shipped: list[Path] = []
    for entries in generated["content"].values():
        for entry in entries:
            source = PACK_DIRECTORY / entry["source"]
            shipped.extend(source / relative for relative in entry["files"])
    for relative in generated.get("files", {}):
        shipped.append(PACK_DIRECTORY / relative)
    return shipped


def test_the_pack_file_declares_the_id_boepie_looks_for() -> None:
    pack = _pack()["pack"]
    assert isinstance(pack, dict)
    assert (pack["id"], pack["name"]) == (PACK_ID, PACK_NAME)


def test_the_guides_are_notes_for_the_machine_not_context_for_one_project() -> None:
    """Brian, 2026-12-09: the guides are general knowledge about stimela and
    reduction, so they go to kennis's machine-wide notes, and no part of the
    pack needs a project's `.context/` bundle."""
    pack = _pack()
    assert "context" not in pack
    corpus = pack["corpus"]
    assert isinstance(corpus, dict)
    assert [entry["source"] for entry in corpus.get("notes", [])] == ["content/"]


def test_the_pack_ships_content() -> None:
    """A pack whose block lists nothing would pass every other test here."""
    assert len(_shipped_files()) >= 30


@pytest.mark.parametrize("pattern", [PRIVATE_NAMES, REMOVED_TOOLS], ids=["private", "removed"])
def test_no_shipped_file_names_a_private_library_or_a_removed_tool(
    pattern: re.Pattern[str],
) -> None:
    offending = [
        f"{path.relative_to(PACK_DIRECTORY)}: {match.group(0)}"
        for path in [PACK_FILE, *_shipped_files()]
        for match in pattern.finditer(path.read_text(encoding="utf-8"))
    ]
    assert offending == []


def test_every_cited_paper_is_declared() -> None:
    corpus = _pack()["corpus"]
    assert isinstance(corpus, dict)
    declared = {entry["citekey"] for entry in corpus["literature"]}
    cited = {
        f"{path.relative_to(PACK_DIRECTORY)}: {citekey}"
        for path in _shipped_files()
        for citekey in CITEKEY.findall(path.read_text(encoding="utf-8"))
        if citekey not in declared
    }
    assert cited == set()


@pytest.mark.skipif(shutil.which("kennis") is None, reason="kennis is not installed")
def test_kennis_validates_the_pack() -> None:
    """The digest check: a shipped file changed since `kennis pack update`."""
    kennis = shutil.which("kennis")
    assert kennis is not None
    result = subprocess.run(
        [kennis, "pack", "validate", str(PACK_FILE)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_paper_says_what_it_is_before_it_is_fetched() -> None:
    """An entry with a citekey is never looked up, so what it omits stays
    unknown until a sync: `kennis pack show` listed such papers as "(no
    date)" with no title or authors."""
    corpus = _pack()["corpus"]
    assert isinstance(corpus, dict)
    incomplete = [
        entry["citekey"]
        for entry in corpus["literature"]
        if not (entry.get("title") and entry.get("year") and entry.get("authors"))
    ]
    assert incomplete == []


def _matches(pattern: str, relative: str) -> bool:
    """kennis's include and exclude globs: `**/` is zero or more folders, `*` stays in one."""
    expression = re.escape(pattern).replace(r"\*\*/", "(?:[^/]+/)*").replace(r"\*", "[^/]*")
    return re.fullmatch(expression, relative) is not None


def test_every_file_under_content_is_a_guide_the_pack_ships_or_excludes() -> None:
    """A file the pack's patterns pass over still ships in the wheel, read by nothing."""
    (notes,) = yaml.safe_load(PACK_FILE.read_text())["corpus"]["notes"]
    content = PACK_DIRECTORY / notes["source"]
    for path in content.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(content).as_posix()
        included = any(_matches(pattern, relative) for pattern in notes["include"])
        excluded = any(_matches(pattern, relative) for pattern in notes.get("exclude", []))
        assert included or excluded, f"{relative} is in the wheel but not in the pack"
