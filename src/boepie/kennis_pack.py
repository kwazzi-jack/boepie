"""Whether kennis holds boepie's stimela pack, read from kennis's store on disk.

boepie and kennis live in different environments - boepie in the
workspace's, kennis as a global tool - so boepie cannot import kennis to
ask. It reads the store kennis's own server reads at startup instead:

1. the corpus root, in kennis's order: `KENNIS_CORPUS_ROOT`, then
   `[corpus] root` in kennis's `config.toml` (in `KENNIS_CONFIG_DIR`, else
   the platform config directory), then the platform data directory;
2. a corpus is a git repository at that root, which is kennis's own test;
3. the pack is held when `packs/<PACK_ID>/state.json` parses, names
   `PACK_ID`, and carries a version - the file kennis writes last when it
   installs a pack.

This mirrors another project's layout rather than a published contract,
so a change in kennis reads here as "not held". That failure is quiet but
not wrong in a harmful direction: the agent is told no stimela knowledge is
available and searches nothing. `tests/test_kennis_pack.py` pins the
layout assumed.

Reads only, never imports `pipeline/` or fastmcp, so the global install can
use it for the status report as well as the server.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

import tomlkit
from platformdirs import user_config_dir, user_data_dir
from tomlkit.exceptions import TOMLKitError

# The id the pack declares in `pack.id`, and so the directory kennis stores
# it under. Not `boepie`: the pack describes stimela, and kennis names a
# pack's file after its id, which the plan calls `stimela.ken.yml`.
PACK_ID: Final = "stimela"

_CORPUS_ROOT_VARIABLE: Final = "KENNIS_CORPUS_ROOT"
_CONFIG_DIR_VARIABLE: Final = "KENNIS_CONFIG_DIR"


@dataclass(frozen=True)
class KennisAbsent:
    """No kennis corpus at the root kennis would use."""

    corpus_root: Path


@dataclass(frozen=True)
class PackNotHeld:
    """A kennis corpus exists and does not hold the stimela pack."""

    corpus_root: Path


@dataclass(frozen=True)
class PackHeld:
    """kennis holds the stimela pack, at the version it recorded."""

    corpus_root: Path
    version: str


KennisHolding: TypeAlias = KennisAbsent | PackNotHeld | PackHeld


def kennis_corpus_root() -> Path:
    """Where kennis keeps its corpus, resolved as kennis resolves it."""
    override = os.environ.get(_CORPUS_ROOT_VARIABLE)
    if override:
        return Path(override).expanduser()
    configured = _configured_root()
    if configured:
        return Path(configured).expanduser()
    return Path(user_data_dir("kennis"))


def _configured_root() -> str:
    """`[corpus] root` from kennis's settings, or empty when it is not set.

    A file that will not parse counts as unset. kennis itself refuses to
    start on it, but boepie only wants to know whether a pack is held, and
    a server that will not start over another tool's settings is worse than
    a guess at kennis's default root.
    """
    config_dir_override = os.environ.get(_CONFIG_DIR_VARIABLE)
    config_dir = (
        Path(config_dir_override).expanduser()
        if config_dir_override
        else Path(user_config_dir("kennis"))
    )
    try:
        document = tomlkit.parse((config_dir / "config.toml").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, TOMLKitError):
        return ""
    corpus = document.get("corpus")
    if not isinstance(corpus, dict):
        return ""
    root = corpus.get("root")
    return str(root) if isinstance(root, str) else ""


def read_kennis_holding() -> KennisHolding:
    """Whether kennis, as configured on this machine, holds the stimela pack."""
    corpus_root = kennis_corpus_root()
    if not (corpus_root / ".git").is_dir():
        return KennisAbsent(corpus_root)
    version = _held_version(corpus_root / "packs" / PACK_ID / "state.json")
    if version is None:
        return PackNotHeld(corpus_root)
    return PackHeld(corpus_root, version)


def _held_version(state_path: Path) -> str | None:
    """The version `state.json` records, or None when it does not say the
    stimela pack is installed."""
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(state, dict) or state.get("pack_id") != PACK_ID:
        return None
    version = state.get("pack_version")
    return version if isinstance(version, str) and version else None
