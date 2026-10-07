"""`boepie serve` as a real process: what it writes outside the protocol.

Under the stdio transport stdout is the JSON-RPC wire, so a byte written
there that is not a message breaks the client. stderr is where a client
collects diagnostics, so a logo there is noise in every session's log.
A real subprocess, unbuffered, because a stray write held in a buffer is
discarded at exit and the guard would pass.

This covers starting and stopping, with no tool called. stimela logs only
when a tool loads its configuration; that path is guarded by
`test_a_pipeline_tool_writes_nothing_to_stdout`, which runs a real
`list_cabs`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _serve_until_end_of_input() -> subprocess.CompletedProcess[str]:
    environment = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        # The interpreter's own directory and the system's, so no real
        # kennis is reached: the instructions would depend on this machine.
        "PATH": os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"]),
    }
    return subprocess.run(
        [sys.executable, "-m", "boepie", "serve"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        env=environment,
        timeout=120,
        check=False,
    )


def test_serve_writes_nothing_to_stdout_and_no_banner_to_stderr() -> None:
    result = _serve_until_end_of_input()

    assert result.stdout == ""
    assert "FastMCP" not in result.stderr
    # The logo's block characters, by code point so this file stays ASCII.
    assert chr(0x2580) not in result.stderr and chr(0x2584) not in result.stderr
