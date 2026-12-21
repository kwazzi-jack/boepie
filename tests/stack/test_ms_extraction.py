"""Exact flag fraction and baseline range, against MeasurementSets built here.

``data/meerkat.ms`` cannot separate an exact answer from one read off the
first rows: every visibility in it is flagged, and its first 10,000 rows
already reach 7642 of its 7698 m. These MeasurementSets are built so that
the first rows are unrepresentative.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from casacore.tables import default_ms, table

from boepie.ms.extraction import extract_uv_info
from boepie.ms.statistics import flag_fractions, read_labels

# Rows beyond the 1000 and 10,000 the sampled reads looked at.
_ROWS = 12_000
_CHANNELS = 4
_CORRELATIONS = 2


def _write_measurement_set(
    path: Path,
    antenna_x_metres: list[float],
    baselines: list[tuple[int, int]],
) -> None:
    """Write an MS whose rows cycle through ``baselines``, all unflagged, UVW zero.

    Antennas lie on the ITRF x axis at ``antenna_x_metres``, so the physical
    length of baseline (i, j) is |x_i - x_j|, while every projected uv
    distance is 0.
    """
    measurement_set = default_ms(str(path))
    try:
        measurement_set.addrows(_ROWS)
        antenna1 = np.array([baselines[row % len(baselines)][0] for row in range(_ROWS)])
        antenna2 = np.array([baselines[row % len(baselines)][1] for row in range(_ROWS)])
        measurement_set.putcol("ANTENNA1", antenna1)
        measurement_set.putcol("ANTENNA2", antenna2)
        measurement_set.putcol("UVW", np.zeros((_ROWS, 3)))
        measurement_set.putcol("FLAG", np.zeros((_ROWS, _CHANNELS, _CORRELATIONS), dtype=bool))
        measurement_set.putcol("FLAG_ROW", np.zeros(_ROWS, dtype=bool))
    finally:
        measurement_set.close()

    antennas = table(str(path / "ANTENNA"), readonly=False, ack=False)
    try:
        antennas.addrows(len(antenna_x_metres))
        positions = np.zeros((len(antenna_x_metres), 3))
        positions[:, 0] = antenna_x_metres
        antennas.putcol("POSITION", positions)
    finally:
        antennas.close()


def _whole_flagged_fraction(path: Path) -> float:
    with table(str(path), ack=False) as main:
        records = flag_fractions(main, [], read_labels(path))
    return next(record.value for record in records if record.group == "all")


@pytest.fixture
def measurement_set(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.ms"
    _write_measurement_set(path, [0.0, 100.0, 1000.0], [(0, 1), (1, 2), (1, 1)])
    return path


def test_the_flagged_fraction_counts_every_row(measurement_set: Path) -> None:
    """Flagging concentrated at the start is not the whole MS's fraction."""
    flagged_rows = 6000
    with table(str(measurement_set), readonly=False, ack=False) as main:
        main.putcol(
            "FLAG",
            np.ones((flagged_rows, _CHANNELS, _CORRELATIONS), dtype=bool),
            startrow=0,
            nrow=flagged_rows,
        )
    fraction = _whole_flagged_fraction(measurement_set)
    assert fraction == pytest.approx(flagged_rows / _ROWS)


def test_a_row_flag_flags_every_cell_of_its_row(measurement_set: Path) -> None:
    """FLAG_ROW set flags the row even where FLAG says nothing is flagged."""
    with table(str(measurement_set), readonly=False, ack=False) as main:
        main.putcell("FLAG_ROW", _ROWS - 1, True)
        main.putcell("FLAG", 0, np.array([[True, False]] + [[False, False]] * 3))
    fraction = _whole_flagged_fraction(measurement_set)
    cells = _ROWS * _CHANNELS * _CORRELATIONS
    assert fraction == pytest.approx((_CHANNELS * _CORRELATIONS + 1) / cells)


def test_baselines_are_the_physical_lengths_of_the_pairs_with_data(
    measurement_set: Path,
) -> None:
    """(0,1) is 100 m and (1,2) 900 m; (0,2) holds no data and (1,1) is no baseline."""
    with table(str(measurement_set), ack=False) as main:
        lengths = extract_uv_info(main)["baseline_lengths_m"]
    assert lengths == pytest.approx((100.0, 900.0))
