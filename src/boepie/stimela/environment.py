# boepie/stimela/environment.py
"""The environment variables boepie's stimela tools read.

There is no config file. Which stimela libraries the tools see is a choice
per workspace, not per machine, and it moves to the workspace's
`boepie.toml` with the binding (milestone 2). Until then each setting is
an environment variable, read once at import.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

_SOURCES_VARIABLE = "BOEPIE_PIPELINE_SOURCES"
_DEFAULT_SOURCES = ("cultcargo::",)


def pipeline_sources_from(environment: Mapping[str, str]) -> list[str]:
    """The configured sources: the variable's comma-separated items, or
    cult-cargo when it is unset.

    Comma-separated because an environment variable is one string and
    these are paths and `module::path` specs, which contain no comma. Set
    but empty means "discovery alone", not "the default".
    """
    raw = environment.get(_SOURCES_VARIABLE)
    if raw is None:
        return list(_DEFAULT_SOURCES)
    return [item.strip() for item in raw.split(",") if item.strip()]


# stimela sources merged into the resolved config the cab and recipe tools
# read, in stimela's own spelling (`cultcargo::`, `otherlib.recipes::`, a
# plain path). Loading them is a one-off ~10s cost per process, so this list
# is deliberately for *installed libraries* only: a recipe file the user is
# working on is layered on per call instead, via a recipe tool's
# `recipe_file` argument.
#
# A *configured* source is loaded strictly - it is an explicit instruction -
# while a discovered one is tolerated if it will not resolve.
PIPELINE_SOURCES: list[str] = pipeline_sources_from(os.environ)

# Whether to scan the installed environment for stimela libraries on top of
# PIPELINE_SOURCES. On by default: `stimela doc otherlib.recipes::thing` is a
# runtime lookup against whatever the user typed, so a server reading only a
# configured list is blind to a library already installed in the same venv -
# and an agent cannot be expected to invent that `module::path` spelling.
#
# For everyday use there is nothing to tune, since discovery is what makes
# the common case need no configuration at all. The off switch exists for reproducibility - pinning
# exactly which libraries an agent can see, which matters when comparing
# runs - not as a preference.
PIPELINE_DISCOVER: bool = os.environ.get("BOEPIE_PIPELINE_DISCOVER", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)

# Where scabha caches parsed configs. Pointed at stimela's own cache
# directory rather than scabha's `~/.cache/configuratt` default so boepie
# and the `stimela` CLI share one cache instead of each paying the parse.
# `stimela.main` sets exactly this; nothing else does, so an in-process
# caller has to set it itself.
STIMELA_CONFIG_CACHE_DIR: Path = Path(
    os.environ.get(
        "BOEPIE_STIMELA_CONFIG_CACHE_DIR", str(Path.home() / ".cache" / "stimela-configs")
    )
)
