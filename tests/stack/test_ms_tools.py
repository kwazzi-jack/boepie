"""Tests for the MeasurementSet MCP tool `ms_info`: its summary, sections and values.

The tests build their own MeasurementSet: 64 MeerKAT-like antennas, one
field, one spectral window, every cross-correlation for three integrations.
A real one cannot ship with the repository (the simulated MeerKAT set on
Brian's machine is 95 MB and gitignored), and CI has no other. A couple of
tests monkeypatch MSInfo.from_path where the point is the error path, not
casacore I/O.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table
from fastmcp import Client
from fastmcp.client.transports import FastMCPTransport

from boepie.ms import MSInfo
from boepie.ms.tools import _expand_sections, _load, ms_info

# Relative on purpose: two tests check the title echoes the path as given.
_MS_PATH = "synthetic.ms"
_TELESCOPE = "MeerKAT"
_ANTENNAS = 64
_CHANNELS = 4
_CORRELATIONS = 2
_INTEGRATIONS = 3
_INTEGRATION_SECONDS = 8.0
_START_SECONDS = 5.0e9
# Roughly the MeerKAT array centre in ITRF, metres.
_ARRAY_CENTRE = np.array([5109224.0, 2006790.0, -3239100.0])


def _open_subtable(path: Path, name: str) -> table:
    return table(f"{path}::{name}", readonly=False, ack=False)


def _write_measurement_set(path: Path) -> None:
    """Write a small MeerKAT-like MS: every cross-correlation, unflagged, DATA all ones."""
    description = maketabdesc(
        [makearrcoldesc("DATA", 0j, ndim=2, shape=[_CHANNELS, _CORRELATIONS], valuetype="complex")]
    )
    measurement_set = default_ms(str(path), description)
    try:
        positions = _ARRAY_CENTRE + np.random.default_rng(1).uniform(-4000, 4000, (_ANTENNAS, 3))
        names = [f"m{index:03d}" for index in range(_ANTENNAS)]
        antenna = _open_subtable(path, "ANTENNA")
        antenna.addrows(_ANTENNAS)
        antenna.putcol("NAME", names)
        antenna.putcol("STATION", names)
        antenna.putcol("POSITION", positions)
        antenna.putcol("DISH_DIAMETER", np.full(_ANTENNAS, 13.5))
        antenna.putcol("TYPE", ["GROUND-BASED"] * _ANTENNAS)
        antenna.putcol("MOUNT", ["ALT-AZ"] * _ANTENNAS)
        antenna.close()

        end_seconds = _START_SECONDS + _INTEGRATION_SECONDS * _INTEGRATIONS
        observation = _open_subtable(path, "OBSERVATION")
        observation.addrows(1)
        observation.putcol("TELESCOPE_NAME", [_TELESCOPE])
        observation.putcol("TIME_RANGE", np.array([[_START_SECONDS, end_seconds]]))
        observation.putcol("OBSERVER", ["synthetic"])
        observation.putcol("PROJECT", ["boepie-tests"])
        observation.close()

        direction = np.array([[[0.5, -0.6]]])
        field = _open_subtable(path, "FIELD")
        field.addrows(1)
        field.putcol("NAME", ["target"])
        for column in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR"):
            field.putcol(column, direction)
        field.close()

        width_hz = 2.0e8
        frequencies_hz = 1.284e9 + width_hz * np.arange(_CHANNELS)
        window = _open_subtable(path, "SPECTRAL_WINDOW")
        window.addrows(1)
        window.putcol("NAME", ["spw0"])
        window.putcol("NUM_CHAN", np.array([_CHANNELS]))
        window.putcol("CHAN_FREQ", frequencies_hz[None])
        for column in ("CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION"):
            window.putcol(column, np.full((1, _CHANNELS), width_hz))
        window.putcol("REF_FREQUENCY", frequencies_hz[:1])
        window.putcol("TOTAL_BANDWIDTH", np.array([width_hz * _CHANNELS]))
        window.close()

        polarization = _open_subtable(path, "POLARIZATION")
        polarization.addrows(1)
        polarization.putcol("NUM_CORR", np.array([_CORRELATIONS]))
        polarization.putcol("CORR_TYPE", np.array([[9, 12]]))  # XX, YY
        polarization.putcol("CORR_PRODUCT", np.array([[[0, 0], [1, 1]]]))
        polarization.close()

        data_description = _open_subtable(path, "DATA_DESCRIPTION")
        data_description.addrows(1)
        data_description.putcol("SPECTRAL_WINDOW_ID", np.array([0]))
        data_description.putcol("POLARIZATION_ID", np.array([0]))
        data_description.close()

        pairs = [
            (first, second) for first in range(_ANTENNAS) for second in range(first + 1, _ANTENNAS)
        ]
        rows = len(pairs) * _INTEGRATIONS
        measurement_set.addrows(rows)
        antenna1 = np.tile([pair[0] for pair in pairs], _INTEGRATIONS)
        antenna2 = np.tile([pair[1] for pair in pairs], _INTEGRATIONS)
        times = np.repeat(
            _START_SECONDS + _INTEGRATION_SECONDS * np.arange(_INTEGRATIONS), len(pairs)
        )
        measurement_set.putcol("ANTENNA1", antenna1)
        measurement_set.putcol("ANTENNA2", antenna2)
        measurement_set.putcol("TIME", times)
        measurement_set.putcol("TIME_CENTROID", times)
        measurement_set.putcol("INTERVAL", np.full(rows, _INTEGRATION_SECONDS))
        measurement_set.putcol("EXPOSURE", np.full(rows, _INTEGRATION_SECONDS))
        measurement_set.putcol("UVW", positions[antenna1] - positions[antenna2])
        measurement_set.putcol("SCAN_NUMBER", np.ones(rows, dtype=np.int32))
        measurement_set.putcol("FLAG", np.zeros((rows, _CHANNELS, _CORRELATIONS), dtype=bool))
        measurement_set.putcol("DATA", np.ones((rows, _CHANNELS, _CORRELATIONS), dtype=complex))
    finally:
        measurement_set.close()


@pytest.fixture(scope="module", autouse=True)
def _in_a_directory_holding_the_measurement_set(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Build the MS once per module and run every test beside it, so _MS_PATH resolves."""
    directory = tmp_path_factory.mktemp("measurement_set")
    _write_measurement_set(directory / _MS_PATH)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(directory)
        yield


def _text(result: object) -> str:
    """Extract the first text item from an MCP call_tool result."""
    content = getattr(result, "content", None)
    if content:
        return str(getattr(content[0], "text", content[0]))
    return str(result)


@pytest.fixture(scope="module")
def loaded_info() -> MSInfo:
    """Loaded MSInfo for the synthetic MeasurementSet, shared across tests."""
    return MSInfo.from_path(_MS_PATH)


def _group_names(report: str) -> list[str]:
    """Pull out the group-name lines (unindented, no colon) from an F3 report."""
    lines = report.splitlines()[1:]  # drop the "# <path>" title line
    return [line for line in lines if line and ":" not in line]


# ---------------------------------------------------------------------------
# Section alias expansion (physical / data), dedup, ordering
# ---------------------------------------------------------------------------


def test_physical_alias_expands_to_nine_groups_in_display_order():
    expanded = _expand_sections(["physical"])
    assert expanded == [
        "observation",
        "array",
        "frequency",
        "data_dimensions",
        "temporal",
        "spatial",
        "polarization",
        "data_quality",
        "uv_coverage",
    ]


def test_data_alias_expands_to_four_groups_in_display_order():
    expanded = _expand_sections(["data"])
    # Display order (from MSInfo.__display_groups__), not alias-declaration order.
    assert expanded == ["data_columns", "scan_state", "file_info", "software"]


def test_aliases_and_individual_keys_are_mixable_and_deduplicated():
    # "scan_state" is already covered by the "data" alias - no duplicate.
    expanded = _expand_sections(["data", "scan_state", "frequency"])
    assert expanded == ["frequency", "data_columns", "scan_state", "file_info", "software"]
    assert expanded.count("scan_state") == 1


def test_physical_and_individual_key_mix_preserves_display_order():
    expanded = _expand_sections(["physical", "scan_state"])
    assert expanded == [
        "observation",
        "array",
        "frequency",
        "data_dimensions",
        "temporal",
        "spatial",
        "polarization",
        "data_quality",
        "uv_coverage",
        "scan_state",
    ]


def test_ms_info_sections_physical_alias_contains_only_physical_groups(loaded_info: MSInfo):
    report = ms_info(ms=[_MS_PATH], sections=["physical"])
    groups = _group_names(report)
    assert groups == [
        "observation",
        "array",
        "frequency",
        "data_dimensions",
        "temporal",
        "spatial",
        "polarization",
        "data_quality",
        "uv_coverage",
    ]
    assert "data_columns" not in groups
    assert "scan_state" not in groups


def test_ms_info_sections_data_alias_contains_only_data_groups(loaded_info: MSInfo):
    report = ms_info(ms=[_MS_PATH], sections=["data"])
    groups = _group_names(report)
    # "software" (casa_version, history_summary) renders no rows for this
    # fixture and is omitted entirely, same as get_cab_schema omitting an
    # empty inputs/outputs section rather than printing a bare header.
    assert groups == ["data_columns", "scan_state", "file_info"]
    assert "observation" not in groups


def test_ms_info_physical_and_data_return_everything_with_renderable_data(loaded_info: MSInfo):
    report = ms_info(ms=[_MS_PATH], sections=["physical", "data"])
    groups = _group_names(report)
    # Every group except "software" has at least one non-null field in this
    # fixture; empty groups are omitted rather than printed with no rows.
    assert set(groups) == {g["key"] for g in MSInfo.__display_groups__} - {"software"}


def test_ms_info_sections_individual_key_still_works(loaded_info: MSInfo):
    report = ms_info(ms=[_MS_PATH], sections=["array"])
    assert _group_names(report) == ["array"]
    assert "number_of_antennas: 64" in report


# ---------------------------------------------------------------------------
# Unknown section error
# ---------------------------------------------------------------------------


def test_unknown_section_is_one_line_error_listing_aliases_and_keys():
    result = ms_info(ms=[_MS_PATH], sections=["bogus"])
    assert result.startswith("Error:")
    assert "\n" not in result
    assert "bogus" in result
    assert "physical" in result
    assert "data" in result
    assert "observation" in result  # an individual group key is still listed


def test_unknown_section_mixed_with_valid_alias_reports_only_the_bad_one():
    result = ms_info(ms=[_MS_PATH], sections=["physical", "bogus"])
    assert result.startswith("Error: unknown section(s) bogus.")


def test_unknown_section_short_circuits_before_touching_disk():
    # Bad ms_path + bad section: the section error must win without ever
    # trying (and failing) to load the MS.
    result = ms_info(ms=["/no/such/ms"], sections=["bogus"])
    assert result.startswith("Error: unknown section(s) bogus.")


# ---------------------------------------------------------------------------
# ms_info summary and sections: F3 shape
# ---------------------------------------------------------------------------


def test_ms_info_summary_title_line_echoes_given_path_not_absolute(loaded_info: MSInfo):
    report = ms_info([_MS_PATH])
    assert report.splitlines()[0] == f"# {_MS_PATH}"


def test_ms_info_summary_has_no_markdown_beyond_leading_hash(loaded_info: MSInfo):
    report = ms_info([_MS_PATH])
    body = "\n".join(report.splitlines()[1:])
    assert "##" not in body
    assert "**" not in body
    assert "---" not in body


def test_ms_info_summary_is_key_value_not_json(loaded_info: MSInfo):
    report = ms_info([_MS_PATH])
    assert "{" not in report.splitlines()[0]
    assert f"telescope: {_TELESCOPE}" in report


def test_ms_info_sections_title_line_echoes_given_path(loaded_info: MSInfo):
    report = ms_info(ms=[_MS_PATH], sections=["array"])
    assert report.splitlines()[0] == f"# {_MS_PATH}"


def test_ms_info_sections_has_no_markdown_beyond_leading_hash(loaded_info: MSInfo):
    report = ms_info(ms=[_MS_PATH], sections=["physical"])
    body = "\n".join(report.splitlines()[1:])
    assert "##" not in body
    assert "**" not in body
    assert "---" not in body


# ---------------------------------------------------------------------------
# ms_info values: batch shape, partial failure
# ---------------------------------------------------------------------------


def test_ms_info_values_count_line_names_values_and_ms(loaded_info: MSInfo):
    result = ms_info(ms=[_MS_PATH], values=["telescope"])
    count_line = next(line for line in result.splitlines() if line.startswith("# showing"))
    assert count_line == "# showing 1 values across 1 ms"


def test_ms_info_values_returns_requested_values(loaded_info: MSInfo):
    result = ms_info(ms=[_MS_PATH], values=["telescope", "number_of_antennas"])
    lines = [line for line in result.splitlines() if line and not line.startswith("#")]
    assert lines[0] == "ms,name,value"
    assert f"{_MS_PATH},telescope,{_TELESCOPE}" in lines
    assert f"{_MS_PATH},number_of_antennas,{_ANTENNAS}" in lines


def test_ms_info_values_wildcard_pattern_matches_multiple_fields(loaded_info: MSInfo):
    result = ms_info(ms=[_MS_PATH], values=["number_of_*"])
    data_rows = [line for line in result.splitlines() if line.startswith(_MS_PATH)]
    assert len(data_rows) > 1
    assert all(",number_of_" in row for row in data_rows)


def test_ms_info_values_partial_failure_reports_error_line_not_column(loaded_info: MSInfo):
    result = ms_info(ms=[_MS_PATH, "/no/such.ms"], values=["telescope"])
    error_line = next(line for line in result.splitlines() if line.startswith("# error"))
    assert "/no/such.ms" in error_line
    assert "\n" not in error_line  # single physical line

    header = next(line for line in result.splitlines() if line.startswith("ms,"))
    assert "error" not in header.split(",")  # no phantom error column

    count_line = next(line for line in result.splitlines() if line.startswith("# showing"))
    assert "1 values across 1 ms" in count_line

    data_rows = [line for line in result.splitlines() if line.startswith(_MS_PATH)]
    assert len(data_rows) == 1
    assert not any("/no/such.ms" in line for line in data_rows)


def test_ms_info_values_bad_pattern_is_silently_skipped(loaded_info: MSInfo):
    result = ms_info(ms=[_MS_PATH], values=["zzz_no_such_field_*"])
    count_line = next(line for line in result.splitlines() if line.startswith("# showing"))
    assert "0 values across 0 ms" in count_line


# ---------------------------------------------------------------------------
# Errors: one line, well-formed, names a real fix
# ---------------------------------------------------------------------------


def test_missing_ms_is_one_line_error_with_fix_clause():
    result = ms_info(["/no/such/path.ms"])
    assert result.startswith("Error:")
    assert "\n" not in result
    assert result.endswith("Check the path and try again.")


def test_load_collapses_multiline_exception_to_one_line(monkeypatch: pytest.MonkeyPatch):
    def _raise_multiline(_ms_path: str) -> MSInfo:
        raise ValueError("first line\nsecond line\n   third line with padding")

    monkeypatch.setattr(MSInfo, "from_path", staticmethod(_raise_multiline))
    result = _load("whatever.ms")
    assert isinstance(result, str)
    assert "\n" not in result
    assert "first line second line third line with padding" in result


def test_load_collapses_arbitrary_exception_to_one_line(monkeypatch: pytest.MonkeyPatch):
    def _raise_weird(_ms_path: str) -> MSInfo:
        raise RuntimeError("casacore blew up:\n  table locked\n  retry later")

    monkeypatch.setattr(MSInfo, "from_path", staticmethod(_raise_weird))
    result = _load("whatever.ms")
    assert isinstance(result, str)
    assert "\n" not in result
    assert result.startswith("failed to read MS 'whatever.ms':")


def test_ms_info_summary_wraps_load_error_with_error_prefix(monkeypatch: pytest.MonkeyPatch):
    def _raise(_ms_path: str) -> MSInfo:
        raise RuntimeError("boom\nwith a second line")

    monkeypatch.setattr(MSInfo, "from_path", staticmethod(_raise))
    result = ms_info(["whatever.ms"])
    assert result.startswith("Error: failed to read MS 'whatever.ms':")
    assert "\n" not in result


# ---------------------------------------------------------------------------
# Tool registration (rename landed in server.py)
# ---------------------------------------------------------------------------


@pytest.fixture
async def boepie_mcp_client():
    from boepie.server import create_server

    _mcp = create_server()

    async with Client(_mcp) as client:
        yield client


async def test_ms_info_takes_flat_arguments_through_an_mcp_client(
    boepie_mcp_client: Client[FastMCPTransport],
):
    result = await boepie_mcp_client.call_tool(
        "ms_info", {"ms": [_MS_PATH], "values": ["telescope"]}
    )
    text = _text(result)
    assert f"{_MS_PATH},telescope,{_TELESCOPE}" in text


# ---------------------------------------------------------------------------
# ms_info: one tool for the summary, the sections and the values (step 3b)
# ---------------------------------------------------------------------------


def test_ms_info_without_sections_or_values_is_the_summary(loaded_info: MSInfo):
    assert ms_info(ms=[_MS_PATH]) == ms_info(ms=[_MS_PATH], sections=["summary"])
    assert ms_info(ms=[_MS_PATH]) == loaded_info.summary_report(title=_MS_PATH)


def test_ms_info_summarises_every_measurement_set_it_is_given(loaded_info: MSInfo, tmp_path: Path):
    second = tmp_path / "second.ms"
    second.symlink_to(Path(_MS_PATH).resolve())

    report = ms_info(ms=[_MS_PATH, str(second)])

    titles = [line for line in report.splitlines() if line.startswith("# ")]
    assert titles == [f"# {_MS_PATH}", f"# {second}"]


def test_ms_info_reports_a_measurement_set_it_cannot_read_on_one_line_and_goes_on(
    loaded_info: MSInfo,
):
    report = ms_info(ms=["/no/such.ms", _MS_PATH], sections=["array"])

    lines = report.splitlines()
    error_lines = [line for line in lines if line.startswith("Error:")]
    assert len(error_lines) == 1
    assert "/no/such.ms" in error_lines[0]
    assert f"# {_MS_PATH}" in lines
    assert "number_of_antennas: 64" in report


def test_ms_info_gives_sections_then_values_when_asked_for_both(loaded_info: MSInfo):
    report = ms_info(ms=[_MS_PATH], sections=["array"], values=["telescope"])

    assert report.index("number_of_antennas: 64") < report.index("ms,name,value")
    assert f"{_MS_PATH},telescope,{_TELESCOPE}" in report


def test_ms_info_names_the_summary_among_the_valid_sections():
    result = ms_info(ms=[_MS_PATH], sections=["bogus"])
    assert "summary" in result
