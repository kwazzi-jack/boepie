"""Fixtures every test gets.

Only what isolates a test from the machine it runs on belongs here. A
fixture that needs the scientific stack belongs in the test module that
uses it, so that collecting a test which does not need the stack does not
load it: the CI jobs without the stack collect this file too.
"""

from __future__ import annotations

import pytest

# ---------------------------------------------------------------------------
# Environment isolation
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_real_kennis(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never ask the developer's own kennis.

    The server's instructions depend on what kennis holds, so a test that
    reached the real `kennis` would pass or fail by what this machine has
    installed. A test that wants a kennis installs a fake one.
    """
    monkeypatch.setattr("boepie.kennis_pack._find_kennis", lambda: None)
