"""Reading whether kennis holds boepie's pack, from kennis's store on disk.

boepie cannot import kennis: they live in different environments. So these
tests build the store layout boepie assumes - `<root>/.git`,
`<root>/packs/<id>/state.json` - and that layout is itself the thing pinned
here. If kennis moves its store, these fixtures stop describing it, which
is why a concern asks kennis for a stable way to ask.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from boepie.kennis_pack import (
    PACK_ID,
    KennisAbsent,
    PackHeld,
    PackNotHeld,
    kennis_corpus_root,
    read_kennis_holding,
)


def _corpus(root: Path) -> Path:
    (root / ".git").mkdir(parents=True)
    return root


def _install(root: Path, pack_id: str, version: str = "0.3.0", *, named: str | None = None) -> None:
    directory = root / "packs" / pack_id
    directory.mkdir(parents=True)
    state = {"pack_id": named if named is not None else pack_id, "pack_version": version}
    (directory / "state.json").write_text(json.dumps(state), encoding="utf-8")


@pytest.fixture
def corpus_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "kennis-corpus"
    monkeypatch.setenv("KENNIS_CORPUS_ROOT", str(root))
    return root


# ---------------------------------------------------------------------------
# The three cases
# ---------------------------------------------------------------------------


def test_no_corpus_at_the_root_is_no_kennis(corpus_root: Path) -> None:
    assert read_kennis_holding() == KennisAbsent(corpus_root)


def test_a_directory_that_is_not_a_corpus_is_no_kennis(corpus_root: Path) -> None:
    """kennis's own test for a corpus is a git repository at the root."""
    corpus_root.mkdir()
    _install(corpus_root, PACK_ID)

    assert read_kennis_holding() == KennisAbsent(corpus_root)


def test_a_corpus_without_the_pack_does_not_hold_it(corpus_root: Path) -> None:
    _corpus(corpus_root)

    assert read_kennis_holding() == PackNotHeld(corpus_root)


def test_a_corpus_with_the_pack_holds_it_at_its_version(corpus_root: Path) -> None:
    _install(_corpus(corpus_root), PACK_ID, "0.3.0")

    assert read_kennis_holding() == PackHeld(corpus_root, "0.3.0")


def test_another_pack_is_not_boepies(corpus_root: Path) -> None:
    """The real store on the machine this was written on holds a leftover
    test pack with id `boepie`. It is not the stimela pack."""
    _install(_corpus(corpus_root), "boepie")

    assert read_kennis_holding() == PackNotHeld(corpus_root)


def test_a_state_file_that_will_not_parse_is_not_held(corpus_root: Path) -> None:
    _install(_corpus(corpus_root), PACK_ID)
    (corpus_root / "packs" / PACK_ID / "state.json").write_text("{", encoding="utf-8")

    assert read_kennis_holding() == PackNotHeld(corpus_root)


def test_a_state_file_naming_another_pack_is_not_held(corpus_root: Path) -> None:
    _install(_corpus(corpus_root), PACK_ID, named="other")

    assert read_kennis_holding() == PackNotHeld(corpus_root)


def test_a_state_file_without_a_version_is_not_held(corpus_root: Path) -> None:
    _install(_corpus(corpus_root), PACK_ID)
    (corpus_root / "packs" / PACK_ID / "state.json").write_text(
        json.dumps({"pack_id": PACK_ID}), encoding="utf-8"
    )

    assert read_kennis_holding() == PackNotHeld(corpus_root)


# ---------------------------------------------------------------------------
# Where the corpus is: kennis's own order
# ---------------------------------------------------------------------------


def _kennis_config(config_dir: Path, root: Path) -> None:
    config_dir.mkdir(parents=True)
    (config_dir / "config.toml").write_text(
        f'[corpus]\nroot = "{root.as_posix()}"\n', encoding="utf-8"
    )


def test_the_environment_names_the_root_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _kennis_config(tmp_path / "config", tmp_path / "from-config")
    monkeypatch.setenv("KENNIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("KENNIS_CORPUS_ROOT", str(tmp_path / "from-env"))

    assert kennis_corpus_root() == tmp_path / "from-env"


def test_kennis_settings_name_the_root_without_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _kennis_config(tmp_path / "config", tmp_path / "from-config")
    monkeypatch.setenv("KENNIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("KENNIS_CORPUS_ROOT", raising=False)

    assert kennis_corpus_root() == tmp_path / "from-config"


def test_the_platform_data_directory_is_the_last_resort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KENNIS_CORPUS_ROOT", raising=False)
    monkeypatch.setenv("KENNIS_CONFIG_DIR", str(tmp_path / "no-config"))
    monkeypatch.setattr(
        "boepie.kennis_pack.user_data_dir", lambda name: str(tmp_path / "data" / name)
    )

    assert kennis_corpus_root() == tmp_path / "data" / "kennis"


def test_kennis_settings_that_will_not_parse_fall_back_to_the_data_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """kennis would refuse to start on this file; boepie only wants to know
    whether a pack is held, and a guess at the default root is better than
    a server that will not start."""
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.toml").write_text("[corpus\n", encoding="utf-8")
    monkeypatch.delenv("KENNIS_CORPUS_ROOT", raising=False)
    monkeypatch.setenv("KENNIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(
        "boepie.kennis_pack.user_data_dir", lambda name: str(tmp_path / "data" / name)
    )

    assert kennis_corpus_root() == tmp_path / "data" / "kennis"
