"""A file write that survives an interrupt."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from boepie._atomic import replace_file


def test_replace_file_writes_text_and_creates_parents(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "deeper" / "manifest.json"
    replace_file(target, json.dumps({"index_id": "bm25"}))
    assert json.loads(target.read_text(encoding="utf-8")) == {"index_id": "bm25"}


def test_replace_file_writes_bytes(tmp_path: Path) -> None:
    target = tmp_path / "figure.png"
    replace_file(target, b"\x89PNG\r\n")
    assert target.read_bytes() == b"\x89PNG\r\n"


def test_replace_file_leaves_the_previous_content_when_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Ctrl-C between writing the temporary and renaming it into place.

    `AGENTS.md` is the case that matters: it is the user's own hand-written
    file, boepie only appends a pointer line to it, and there is no backup.
    """
    target = tmp_path / "AGENTS.md"
    target.write_text("the user's own notes\n", encoding="utf-8")

    def interrupted(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("boepie._atomic.os.replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        replace_file(target, "replacement\n")

    assert target.read_text(encoding="utf-8") == "the user's own notes\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["AGENTS.md"]
