"""MeasurementSets at the edges: empty, missing antennas, data that starts late (#40).

Each is built here so that a reader that assumes rows, or reads only the
first rows, gives a wrong answer rather than a right one by luck.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table

from boepie.pipeline.measurement_set import (
    GetMsFieldsInput,
    GetMsInfoInput,
    get_ms_fields,
    get_ms_info,
    get_ms_summary,
)
from boepie.pipeline.ms.extraction import read_antenna_table

_ROWS = 12_000
_CHANNELS = 4
_CORRELATIONS = 2


def _with_data_column(path: Path, rows: int) -> None:
    """An MS of `rows` rows with a fixed-shape complex DATA column, all zero."""
    description = maketabdesc(
        makearrcoldesc("DATA", 0j, shape=[_CHANNELS, _CORRELATIONS], valuetype="complex")
    )
    measurement_set = default_ms(str(path), description)
    try:
        if rows:
            measurement_set.addrows(rows)
            measurement_set.putcol(
                "DATA", np.zeros((rows, _CHANNELS, _CORRELATIONS), dtype=np.complex64)
            )
    finally:
        measurement_set.close()


@pytest.fixture
def empty_ms(tmp_path: Path) -> Path:
    path = tmp_path / "empty.ms"
    _with_data_column(path, 0)
    return path


def test_the_summary_of_an_empty_ms_says_it_is_empty(empty_ms: Path) -> None:
    text = get_ms_summary(str(empty_ms))

    assert "no rows" in text
    assert "not iterable" not in text
    assert "Check the path" not in text


def test_the_info_of_an_empty_ms_says_it_is_empty(empty_ms: Path) -> None:
    text = get_ms_info(GetMsInfoInput(ms_path=str(empty_ms)))

    assert "no rows" in text
    assert "Check the path" not in text


def test_an_empty_ms_in_a_batch_is_one_error_line_saying_so(empty_ms: Path) -> None:
    text = get_ms_fields(GetMsFieldsInput(ms_paths=[str(empty_ms)], fields=["telescope"]))

    assert "no rows" in text
    assert "Check the path" not in text


def test_an_empty_antenna_table_is_zero_antennas_not_a_crash(tmp_path: Path) -> None:
    path = tmp_path / "no-antennas.ms"
    _with_data_column(path, 10)

    summary = get_ms_summary(str(path))

    assert not summary.startswith("Error"), summary
    assert read_antenna_table(path)["array_center"] is None


@pytest.fixture
def late_data_ms(tmp_path: Path) -> Path:
    """DATA is zero in its first half and nonzero in its second."""
    path = tmp_path / "late.ms"
    _with_data_column(path, _ROWS)
    half = _ROWS // 2
    with table(str(path), readonly=False, ack=False) as main:
        main.putcol(
            "DATA",
            np.ones((half, _CHANNELS, _CORRELATIONS), dtype=np.complex64),
            startrow=half,
            nrow=half,
        )
    _add_antennas(path)
    return path


def _add_antennas(path: Path) -> None:
    with table(str(path / "ANTENNA"), readonly=False, ack=False) as antennas:
        antennas.addrows(3)
        antennas.putcol("POSITION", np.array([[0.0, 0, 0], [100.0, 0, 0], [1000.0, 0, 0]]))


def _value_of(report: str, key: str) -> str:
    for line in report.splitlines():
        if line.startswith(f"{key}: "):
            return line.removeprefix(f"{key}: ")
    raise AssertionError(f"no {key} line in:\n{report}")


def test_data_that_starts_late_is_found_nonzero(late_data_ms: Path) -> None:
    report = get_ms_info(GetMsInfoInput(ms_path=str(late_data_ms), sections=["data_columns"]))

    assert "DATA" in _value_of(report, "nonzero_data_columns").split(", ")


def test_the_column_info_is_words_with_its_shape_and_how_it_was_sampled(
    late_data_ms: Path,
) -> None:
    report = get_ms_info(GetMsInfoInput(ms_path=str(late_data_ms), sections=["data_columns"]))
    value = _value_of(report, "data_column_info")

    assert "np.int64" not in value
    assert "{" not in value
    assert f"{_CHANNELS} channels x {_CORRELATIONS} correlations" in value
    assert f"of {_ROWS} rows across the table" in value


def test_an_all_zero_column_says_how_many_rows_were_read(tmp_path: Path) -> None:
    path = tmp_path / "zero.ms"
    _with_data_column(path, _ROWS)
    _add_antennas(path)

    report = get_ms_info(GetMsInfoInput(ms_path=str(path), sections=["data_columns"]))

    assert f"all zero (read 64 of {_ROWS} rows across the table)" in report
    # An empty list is left out of the report altogether.
    assert "nonzero_data_columns:" not in report
