"""A file write that an interrupt cannot leave half-done.

The new bytes land in a sibling temporary file and are renamed over the
target, so a reader sees either the old content or the new one and never a
truncation. `mcp_config` writes an agent's configuration file through it: that
file holds the user's other servers, and there is no backup of it.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def replace_file(path: Path, data: str | bytes, *, encoding: str = "utf-8") -> None:
    """Write `data` to `path` atomically, creating parent directories.

    The target is left untouched if anything goes wrong, including a Ctrl-C
    partway through the write - hence `BaseException` rather than `Exception`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        if isinstance(data, bytes):
            with os.fdopen(handle, "wb") as stream:
                stream.write(data)
        else:
            with os.fdopen(handle, "w", encoding=encoding) as stream:
                stream.write(data)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
