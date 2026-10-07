"""Shared pytest fixtures for boepie tests.

Cab discovery uses runner.list_cab_names(), which reads the resolved
stimela config in-process - no MCP round-trip - so it is safe to use in
test setup without any dependency on the tools under test. Loading that
config costs about ten seconds the first time and is cached for the rest of
the session, which is why the cab fixtures below are module-scoped.
"""

from __future__ import annotations

import fnmatch
from pathlib import Path

import pytest
from fastmcp import Client

from boepie.pipeline.runner import CabSchema, list_cab_names, load_cab_schema
from boepie.server import create_server


# ---------------------------------------------------------------------------
# Environment isolation
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_real_kennis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read the developer's kennis store or settings.

    The server's instructions depend on what kennis holds, so a test built
    on the real store would pass or fail by what this machine happens to
    have installed. Both paths are under `tmp_path` and do not exist; a test
    that wants a store builds one and repoints the variable.
    """
    monkeypatch.setenv("KENNIS_CORPUS_ROOT", str(tmp_path / "kennis-corpus"))
    monkeypatch.setenv("KENNIS_CONFIG_DIR", str(tmp_path / "kennis-config"))


# ---------------------------------------------------------------------------
# MCP client
# ---------------------------------------------------------------------------


@pytest.fixture
async def boepie_client():
    async with Client(create_server()) as client:
        yield client


# ---------------------------------------------------------------------------
# Cab catalogue (module-scoped: cultcargo config is expensive to load once,
# so we load it once per test module and share the result)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def all_cab_names() -> list[str]:
    """Sorted list of every cab name available in the cultcargo installation."""
    names = list_cab_names()
    assert names, "No cabs found - is cultcargo installed?"
    return names


@pytest.fixture(scope="module")
def casa_cab_names(all_cab_names: list[str]) -> list[str]:
    """Cab names that belong to the casa.* namespace."""
    return [name for name in all_cab_names if name.startswith("casa.")]


@pytest.fixture(scope="module")
def non_casa_cab_names(all_cab_names: list[str]) -> list[str]:
    """Cab names outside the casa.* namespace."""
    return [name for name in all_cab_names if not name.startswith("casa.")]


@pytest.fixture(scope="module")
def pfb_cab_names(all_cab_names: list[str]) -> list[str]:
    """Cab names containing 'pfb' - used to test mid-string wildcard patterns."""
    return [name for name in all_cab_names if "pfb" in name]


@pytest.fixture(scope="module")
def pfb_three_char_suffix_cab_names(all_cab_names: list[str]) -> list[str]:
    """Cab names matching 'pfb.???' - used to test the ? single-character wildcard."""
    return fnmatch.filter(all_cab_names, "pfb.???")


@pytest.fixture(scope="module")
def wq_cab_names(all_cab_names: list[str]) -> list[str]:
    """Cab names matching '[wq]*' - used to test character-class patterns."""
    return fnmatch.filter(all_cab_names, "[wq]*")


@pytest.fixture(scope="module")
def non_c_cab_names(all_cab_names: list[str]) -> list[str]:
    """Cab names matching '[!c]*' - used to test negated character-class patterns."""
    return fnmatch.filter(all_cab_names, "[!c]*")


@pytest.fixture(scope="module")
def wsclean_schema() -> CabSchema:
    """Loaded schema for wsclean - a reliable cab with both required and optional inputs."""
    return load_cab_schema("wsclean")


@pytest.fixture(scope="module")
def wsclean_required_input_names(wsclean_schema: CabSchema) -> list[str]:
    """Names of wsclean's required input parameters."""
    return [name for name, param in wsclean_schema.inputs.items() if param.required]


@pytest.fixture(scope="module")
def wsclean_optional_input_names(wsclean_schema: CabSchema) -> list[str]:
    """Names of wsclean's optional input parameters."""
    return [name for name, param in wsclean_schema.inputs.items() if not param.required]
