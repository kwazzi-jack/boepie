"""Build small MeasurementSets with known contents for the MS tests.

A test describes the observation as a schedule of integrations - each one
field, spectral window, scan, state, time and interval - and gets back the
per-row arrays it was written from, so the expected answer is computed in
the test, independently of the code under test. Every integration holds
every cross-correlation of the array; DATA and FLAG start zero and the test
writes what it needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table

SPEED_OF_LIGHT_M_S = 299_792_458.0

type IntArray = np.ndarray[tuple[int], np.dtype[np.int64]]
type FloatArray = np.ndarray[tuple[int], np.dtype[np.float64]]


@dataclass(frozen=True)
class Integration:
    """One integration of the whole array: its row group's keys."""

    time_s: float
    interval_s: float
    field_id: int = 0
    spw_id: int = 0
    scan: int = 1
    state_id: int = 0


@dataclass(frozen=True)
class Layout:
    """The subtables and the schedule of an MS to build."""

    antenna_positions_m: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    schedule: list[Integration]
    channels: int = 4
    correlation_types: tuple[int, ...] = (9, 12)  # XX, YY
    field_names: tuple[str, ...] = ("target",)
    spw_reference_hz: tuple[float, ...] = (1.284e9,)
    channel_width_hz: float = 2.0e5
    dish_diameter_m: float = 13.5
    obs_modes: tuple[str, ...] = ("OBSERVE_TARGET.ON_SOURCE",)
    autocorrelations: bool = False
    telescope: str = "MeerKAT"


@dataclass
class Rows:
    """Per-row keys of the main table, in row order."""

    antenna1: IntArray
    antenna2: IntArray
    time_s: FloatArray
    interval_s: FloatArray
    field_id: IntArray
    spw_id: IntArray
    scan: IntArray
    uvw_m: np.ndarray[tuple[int, int], np.dtype[np.float64]] = field(
        default_factory=lambda: np.zeros((0, 3))
    )

    def __len__(self) -> int:
        return len(self.time_s)


def _subtable(path: Path, name: str) -> table:
    return table(f"{path}::{name}", readonly=False, ack=False)


def _write_subtables(path: Path, layout: Layout) -> None:
    antennas = len(layout.antenna_positions_m)
    names = [f"m{index:03d}" for index in range(antennas)]
    with _subtable(path, "ANTENNA") as antenna:
        antenna.addrows(antennas)
        antenna.putcol("NAME", names)
        antenna.putcol("STATION", names)
        antenna.putcol("POSITION", layout.antenna_positions_m)
        antenna.putcol("DISH_DIAMETER", np.full(antennas, layout.dish_diameter_m))
        antenna.putcol("TYPE", ["GROUND-BASED"] * antennas)
        antenna.putcol("MOUNT", ["ALT-AZ"] * antennas)

    times = [integration.time_s for integration in layout.schedule]
    with _subtable(path, "OBSERVATION") as observation:
        observation.addrows(1)
        observation.putcol("TELESCOPE_NAME", [layout.telescope])
        observation.putcol("TIME_RANGE", np.array([[min(times), max(times)]]))
        observation.putcol("OBSERVER", ["synthetic"])
        observation.putcol("PROJECT", ["boepie-tests"])

    with _subtable(path, "FIELD") as fields:
        fields.addrows(len(layout.field_names))
        fields.putcol("NAME", list(layout.field_names))
        directions = np.array(
            [[[0.5 + 0.1 * index, -0.6]] for index in range(len(layout.field_names))]
        )
        for column in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR"):
            fields.putcol(column, directions)

    windows = len(layout.spw_reference_hz)
    with _subtable(path, "SPECTRAL_WINDOW") as window:
        window.addrows(windows)
        window.putcol("NAME", [f"spw{index}" for index in range(windows)])
        window.putcol("NUM_CHAN", np.full(windows, layout.channels))
        frequencies = np.array(
            [
                reference + layout.channel_width_hz * np.arange(layout.channels)
                for reference in layout.spw_reference_hz
            ]
        )
        window.putcol("CHAN_FREQ", frequencies)
        for column in ("CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION"):
            window.putcol(column, np.full((windows, layout.channels), layout.channel_width_hz))
        window.putcol("REF_FREQUENCY", np.array(layout.spw_reference_hz))
        window.putcol(
            "TOTAL_BANDWIDTH", np.full(windows, layout.channel_width_hz * layout.channels)
        )

    correlations = len(layout.correlation_types)
    with _subtable(path, "POLARIZATION") as polarization:
        polarization.addrows(1)
        polarization.putcol("NUM_CORR", np.array([correlations]))
        polarization.putcol("CORR_TYPE", np.array([layout.correlation_types]))
        polarization.putcol("CORR_PRODUCT", np.zeros((1, correlations, 2), dtype=np.int32))

    with _subtable(path, "DATA_DESCRIPTION") as description:
        description.addrows(windows)
        description.putcol("SPECTRAL_WINDOW_ID", np.arange(windows))
        description.putcol("POLARIZATION_ID", np.zeros(windows, dtype=np.int32))

    with _subtable(path, "STATE") as state:
        state.addrows(len(layout.obs_modes))
        state.putcol("OBS_MODE", list(layout.obs_modes))


def build_measurement_set(path: Path, layout: Layout) -> Rows:
    """Write the MS at ``path`` and return its per-row keys."""
    correlations = len(layout.correlation_types)
    description = maketabdesc(
        [
            makearrcoldesc(
                "DATA", 0j, ndim=2, shape=[layout.channels, correlations], valuetype="complex"
            ),
            makearrcoldesc(
                "CORRECTED_DATA",
                0j,
                ndim=2,
                shape=[layout.channels, correlations],
                valuetype="complex",
            ),
        ]
    )
    measurement_set = default_ms(str(path), description)
    antennas = len(layout.antenna_positions_m)
    first = 0 if layout.autocorrelations else 1
    pairs = [(one, two) for one in range(antennas) for two in range(one + first, antennas)]
    per = len(pairs)
    schedule = layout.schedule
    rows = Rows(
        antenna1=np.tile([pair[0] for pair in pairs], len(schedule)),
        antenna2=np.tile([pair[1] for pair in pairs], len(schedule)),
        time_s=np.repeat([step.time_s for step in schedule], per),
        interval_s=np.repeat([step.interval_s for step in schedule], per),
        field_id=np.repeat([step.field_id for step in schedule], per),
        spw_id=np.repeat([step.spw_id for step in schedule], per),
        scan=np.repeat([step.scan for step in schedule], per),
    )
    positions = layout.antenna_positions_m
    rows.uvw_m = positions[rows.antenna1] - positions[rows.antenna2]
    try:
        total = len(rows)
        measurement_set.addrows(total)
        measurement_set.putcol("ANTENNA1", rows.antenna1)
        measurement_set.putcol("ANTENNA2", rows.antenna2)
        measurement_set.putcol("TIME", rows.time_s)
        measurement_set.putcol("TIME_CENTROID", rows.time_s)
        measurement_set.putcol("INTERVAL", rows.interval_s)
        measurement_set.putcol("EXPOSURE", rows.interval_s)
        measurement_set.putcol("FIELD_ID", rows.field_id)
        measurement_set.putcol("DATA_DESC_ID", rows.spw_id)
        measurement_set.putcol("SCAN_NUMBER", rows.scan)
        measurement_set.putcol("STATE_ID", np.repeat([step.state_id for step in schedule], per))
        measurement_set.putcol("UVW", rows.uvw_m)
        measurement_set.putcol("FLAG", np.zeros((total, layout.channels, correlations), dtype=bool))
        measurement_set.putcol("FLAG_ROW", np.zeros(total, dtype=bool))
    finally:
        measurement_set.close()
    _write_subtables(path, layout)
    return rows


def line_positions(x_metres: list[float]) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Antennas on the ITRF x axis, offset from a MeerKAT-like centre."""
    positions = np.tile(np.array([5109224.0, 2006790.0, -3239100.0]), (len(x_metres), 1))
    positions[:, 0] += np.array(x_metres)
    return positions


def write_column(
    path: Path, column: str, values: np.ndarray[tuple[int, ...], np.dtype[np.generic]]
) -> None:
    with table(str(path), readonly=False, ack=False) as main:
        main.putcol(column, values)
