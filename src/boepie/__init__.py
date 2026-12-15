"""boepie: an MCP server for radio interferometry data reduction."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    # Read from the installed distribution, so `cz bump` raising
    # pyproject.toml's version is the only edit a release needs.
    __version__ = version("boepie")
except PackageNotFoundError:  # pragma: no cover - a source tree never installed
    __version__ = "0.0.0"

__all__ = ["__version__"]
