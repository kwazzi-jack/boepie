"""Extract metadata from CASA MeasurementSets via python-casacore.

Reads observation/antenna/spectral window/field/polarization subtables and
aggregates the main table's scalar columns by TaQL for time, uv and scan information,
never reading FLAG or a visibility column whole. Returns a
plain ``dict`` consumable by :class:`boepie.ms.metadata.MSInfo`.

Adapted from snoepie.utilities.measurement_set, with the astropy-based MJD
conversion replaced by plain ``datetime`` arithmetic so boepie does not need
to depend on astropy.
"""

from __future__ import annotations

import contextlib
import math
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from casacore.tables import table, taql

# MJD epoch: 1858-11-17 00:00:00 UTC. MeasurementSets store times as
# "seconds since the MJD epoch", so converting is a flat offset and does not
# need astropy.
_MJD_EPOCH = datetime(1858, 11, 17, tzinfo=UTC)


def mjd_seconds_to_datetime(mjd_seconds: float) -> datetime:
    """Convert seconds-since-MJD-epoch to a UTC-aware ``datetime``."""
    return _MJD_EPOCH + timedelta(seconds=mjd_seconds)


def get_directory_size_mb(path: Path) -> float:
    """Return the total size of ``path`` on disk in megabytes."""
    total_size = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if os.path.exists(filepath):
                total_size += os.path.getsize(filepath)
    return total_size / (1024 * 1024)


# CASA polarization codes from Stokes.h
_POL_MAP = {
    1: "I",
    2: "Q",
    3: "U",
    4: "V",
    5: "RR",
    6: "RL",
    7: "LR",
    8: "LL",
    9: "XX",
    10: "XY",
    11: "YX",
    12: "YY",
}


def pol_type_to_string(pol_type: int) -> str:
    """Map a CASA polarization integer code to a string like ``'XX'``."""
    return _POL_MAP.get(pol_type, f"POL_{pol_type}")


# Rows read per data column to judge whether it holds anything. Cells are
# read one at a time at evenly spread rows, so a column is never loaded whole.
_DATA_SAMPLE_ROWS = 64


class EmptyMeasurementSet(ValueError):
    """The main table has no rows: there are no visibilities to describe."""

    def __init__(self, ms_path: Path, subtable_rows: dict[str, int]) -> None:
        counts = ", ".join(f"{name} {rows}" for name, rows in subtable_rows.items())
        super().__init__(
            f"'{ms_path}' is a MeasurementSet with no rows in its main table, so it "
            f"holds no visibilities to describe (rows in its subtables: {counts})"
        )


def _subtable_rows(ms_path: Path) -> dict[str, int]:
    rows: dict[str, int] = {}
    for name in ("ANTENNA", "SPECTRAL_WINDOW", "FIELD", "POLARIZATION"):
        if (ms_path / name).exists():
            with table(str(ms_path / name), ack=False) as subtable:
                rows[name] = int(subtable.nrows())
    return rows


def _spread_rows(n_rows: int) -> list[int]:
    """Up to `_DATA_SAMPLE_ROWS` row numbers, evenly spread from the first row to the last."""
    count = min(n_rows, _DATA_SAMPLE_ROWS)
    return sorted({int(row) for row in np.linspace(0, n_rows - 1, count)})


def _shape_words(shape: list[int] | None) -> str:
    if shape is None or len(shape) != 2:
        return f"shape {'x'.join(str(size) for size in shape)}" if shape else "shape unknown"
    channels = "channel" if shape[0] == 1 else "channels"
    correlations = "correlation" if shape[1] == 1 else "correlations"
    return f"{shape[0]} {channels} x {shape[1]} {correlations}"


def _get_data_column_info(tb: table, n_rows: int) -> tuple[list[str], list[str], list[str]]:
    """The complex visibility columns: their names, those holding a nonzero value, and a line each.

    Whether a column holds anything is judged from the cells of up to
    `_DATA_SAMPLE_ROWS` rows evenly spread over the table, not its first
    rows: a column written only for later scans would otherwise read as
    empty. Each line says how many rows were read; reading stops at the
    first nonzero cell. A line has no comma in
    it, because a report joins list items with ", ".
    """
    complex_types = {"complex", "fcomplex", "dcomplex"}
    rows = _spread_rows(n_rows) if n_rows > 0 else []
    names: list[str] = []
    nonzero_names: list[str] = []
    lines: list[str] = []

    for colname in tb.colnames():
        descriptor = tb.getcoldesc(colname)
        value_type = str(descriptor.get("valueType", "")).lower()
        if value_type not in complex_types or descriptor.get("ndim", 0) < 1:
            continue

        # A fixed shape is in the descriptor; otherwise read it from a cell.
        shape: list[int] | None = None
        if "shape" in descriptor:
            shape = [int(size) for size in descriptor["shape"]]
        nonzero = False
        rows_read = 0
        for row in rows:
            try:
                cell = tb.getcell(colname, row)
            except RuntimeError:
                continue  # a variable-shape column may hold no array in a row
            rows_read += 1
            if shape is None:
                shape = [int(size) for size in cell.shape]
            if np.any(cell != 0):
                nonzero = True
                break

        names.append(colname)
        if nonzero:
            nonzero_names.append(colname)
            basis = f"nonzero (read {rows_read} of {n_rows} rows across the table)"
        else:
            basis = f"all zero (read {rows_read} of {n_rows} rows across the table)"
        lines.append(f"{colname} {value_type} {_shape_words(shape)}: {basis}")

    return names, nonzero_names, lines


def extract_ms_metadata(ms_path: Path) -> dict[str, Any]:
    """Extract metadata from a MeasurementSet into a flat dict.

    Opens the main table plus each subtable once, samples the main table
    for time, uv and scan info, and attaches filesystem stats. The result is
    designed to be passed straight into ``MSInfo(**metadata)``.
    """
    metadata: dict[str, Any] = {"path": ms_path}

    tb = table(str(ms_path), ack=False)
    try:
        metadata["number_of_rows"] = tb.nrows()
        if metadata["number_of_rows"] == 0:
            raise EmptyMeasurementSet(ms_path, _subtable_rows(ms_path))

        colnames = tb.colnames()
        metadata["main_table_columns"] = list(colnames)
        metadata["has_data"] = "DATA" in colnames
        metadata["has_corrected_data"] = "CORRECTED_DATA" in colnames
        metadata["has_model_data"] = "MODEL_DATA" in colnames

        names, nonzero_names, lines = _get_data_column_info(tb, metadata["number_of_rows"])
        metadata["available_data_columns"] = names
        metadata["nonzero_data_columns"] = nonzero_names
        metadata["data_column_info"] = lines

        metadata.update(read_observation_table(ms_path))
        metadata.update(read_antenna_table(ms_path))
        metadata.update(read_spectral_window_table(ms_path))
        metadata.update(read_field_table(ms_path))
        metadata.update(read_polarization_table(ms_path))

        metadata.update(extract_time_and_scans(tb, metadata["field_names"], ms_path))
        metadata.update(extract_uv_info(tb))

        n_ant = metadata.get("number_of_antennas", 0)
        metadata["number_of_baselines"] = n_ant * (n_ant - 1) // 2
    finally:
        tb.close()

    metadata["size_on_disk_mb"] = get_directory_size_mb(ms_path)
    stat = ms_path.stat()
    metadata["last_modified"] = datetime.fromtimestamp(stat.st_mtime, tz=UTC)
    metadata["creation_date"] = datetime.fromtimestamp(stat.st_ctime, tz=UTC)

    # The HISTORY subtable is optional.
    with contextlib.suppress(Exception):
        metadata.update(read_history_table(ms_path))

    return metadata


def read_observation_table(ms_path: Path) -> dict[str, Any]:
    obs_path = ms_path / "OBSERVATION"
    empty = {
        "telescope": "Unknown",
        "observer": None,
        "project": None,
        "observation_date": None,
        "observation_id": None,
    }
    if not obs_path.exists():
        return empty

    tb = table(str(obs_path), ack=False)
    try:
        if tb.nrows() == 0:
            return empty
        result: dict[str, Any] = {}
        cols = tb.colnames()
        result["telescope"] = (
            tb.getcol("TELESCOPE_NAME")[0] if "TELESCOPE_NAME" in cols else "Unknown"
        )
        result["observer"] = tb.getcol("OBSERVER")[0] if "OBSERVER" in cols else None
        result["project"] = tb.getcol("PROJECT")[0] if "PROJECT" in cols else None
        if "TIME_RANGE" in cols:
            time_range = tb.getcol("TIME_RANGE")[0]
            result["observation_date"] = mjd_seconds_to_datetime(float(time_range[0]))
        else:
            result["observation_date"] = None
        result["observation_id"] = "0"
        return result
    finally:
        tb.close()


def read_antenna_table(ms_path: Path) -> dict[str, Any]:
    ant_path = ms_path / "ANTENNA"
    if not ant_path.exists():
        return {
            "number_of_antennas": 0,
            "antenna_names": [],
            "antenna_positions_m": None,
            "array_center_m": None,
            "dish_diameters_m": [],
        }

    tb = table(str(ant_path), ack=False)
    try:
        n_antennas = tb.nrows()
        antenna_names: list[str] = list(tb.getcol("NAME")) if "NAME" in tb.colnames() else []

        antenna_positions: list[tuple[float, float, float]] | None = None
        array_center: tuple[float, float, float] | None = None
        if n_antennas > 0 and "POSITION" in tb.colnames():
            positions = tb.getcol("POSITION")
            antenna_positions = [tuple(pos) for pos in positions]
            array_center = tuple(np.mean(positions, axis=0))

        dish_diameters: list[float] = []
        if n_antennas > 0 and "DISH_DIAMETER" in tb.colnames():
            dish_diameters = sorted({float(size) for size in tb.getcol("DISH_DIAMETER")})

        return {
            "number_of_antennas": n_antennas,
            "antenna_names": antenna_names,
            "antenna_positions_m": antenna_positions,
            "array_center_m": array_center,
            "dish_diameters_m": dish_diameters,
        }
    finally:
        tb.close()


def read_spectral_window_table(ms_path: Path) -> dict[str, Any]:
    spw_path = ms_path / "SPECTRAL_WINDOW"
    if not spw_path.exists():
        return {
            "number_of_spectral_windows": 0,
            "number_of_channels": 0,
            "central_frequency_hz": 0.0,
            "channel_width_hz": 0.0,
            "total_bandwidth_hz": 0.0,
            "frequency_range_hz": (0.0, 0.0),
            "spectral_window_info": [],
        }

    tb = table(str(spw_path), ack=False)
    try:
        n_spw = tb.nrows()
        spw_info_list: list[dict[str, Any]] = []
        all_freqs: list[float] = []

        for spw_id in range(n_spw):
            chan_freq = tb.getcell("CHAN_FREQ", spw_id)
            chan_width = tb.getcell("CHAN_WIDTH", spw_id)
            n_channels = len(chan_freq)
            spw_info_list.append(
                {
                    "spw_id": spw_id,
                    "n_channels": n_channels,
                    "freq_start_hz": float(chan_freq[0]),
                    "freq_end_hz": float(chan_freq[-1]),
                    "chan_width_hz": float(np.abs(chan_width[0])),
                }
            )
            all_freqs.extend(chan_freq)

        freq_arr = np.array(all_freqs) if all_freqs else np.array([0.0])
        freq_min = float(np.min(freq_arr))
        freq_max = float(np.max(freq_arr))

        if n_spw > 0:
            first_spw = spw_info_list[0]
            central_frequency = float(tb.getcell("REF_FREQUENCY", 0))
            channel_width = first_spw["chan_width_hz"]
            total_bandwidth = float(tb.getcell("TOTAL_BANDWIDTH", 0))
            number_of_channels = first_spw["n_channels"]
        else:
            central_frequency = 0.0
            channel_width = 0.0
            total_bandwidth = 0.0
            number_of_channels = 0

        return {
            "number_of_spectral_windows": n_spw,
            "number_of_channels": number_of_channels,
            "central_frequency_hz": central_frequency,
            "channel_width_hz": channel_width,
            "total_bandwidth_hz": total_bandwidth,
            "frequency_range_hz": (freq_min, freq_max),
            "spectral_window_info": spw_info_list,
        }
    finally:
        tb.close()


def read_field_table(ms_path: Path) -> dict[str, Any]:
    field_path = ms_path / "FIELD"
    if not field_path.exists():
        return {
            "number_of_fields": 0,
            "field_names": [],
            "phase_center_ra_deg": 0.0,
            "phase_center_dec_deg": 0.0,
        }

    tb = table(str(field_path), ack=False)
    try:
        n_fields = tb.nrows()
        field_names = list(tb.getcol("NAME")) if "NAME" in tb.colnames() else []

        if n_fields > 0 and "PHASE_DIR" in tb.colnames():
            phase_dir = tb.getcell("PHASE_DIR", 0).flatten().tolist()
            # Map RA from [-180, 180] to [0, 360) so pydantic's ge=0 lt=360 holds.
            ra_deg = float(np.degrees(phase_dir[0])) % 360.0
            dec_deg = float(np.degrees(phase_dir[1]))
        else:
            ra_deg = 0.0
            dec_deg = 0.0

        return {
            "number_of_fields": n_fields,
            "field_names": field_names,
            "phase_center_ra_deg": ra_deg,
            "phase_center_dec_deg": dec_deg,
        }
    finally:
        tb.close()


def read_polarization_table(ms_path: Path) -> dict[str, Any]:
    pol_path = ms_path / "POLARIZATION"
    empty = {
        "number_of_polarizations": 0,
        "polarization_types": [],
        "stokes_types": None,
    }
    if not pol_path.exists():
        return empty

    tb = table(str(pol_path), ack=False)
    try:
        if tb.nrows() == 0:
            return empty
        corr_type = tb.getcol("CORR_TYPE")[0]
        pol_types = [pol_type_to_string(int(pt)) for pt in corr_type]
        stokes = {"I", "Q", "U", "V"}
        stokes_types = pol_types if all(pt in stokes for pt in pol_types) else None
        return {
            "number_of_polarizations": len(corr_type),
            "polarization_types": pol_types,
            "stokes_types": stokes_types,
        }
    finally:
        tb.close()


_SCALAR_CHUNK_ROWS = 2_000_000


def _distinct_keys(tb: table) -> dict[str, np.ndarray]:
    """The distinct (FIELD_ID, TIME, INTERVAL) triples, SCAN_NUMBER and STATE_ID values.

    One pass over the scalar columns in chunks of rows, keeping each chunk's
    distinct values only, so memory follows the number of integrations, not
    of rows. A missing column reads as zeros.
    """
    present = set(tb.colnames())
    triples: list[np.ndarray] = []
    scans: list[np.ndarray] = []
    states: list[np.ndarray] = []
    for start in range(0, tb.nrows(), _SCALAR_CHUNK_ROWS):

        def read(name: str, start: int = start) -> np.ndarray:
            if name in present:
                return np.asarray(tb.getcol(name, startrow=start, nrow=_SCALAR_CHUNK_ROWS))
            rows = min(_SCALAR_CHUNK_ROWS, tb.nrows() - start)
            return np.zeros(rows)

        stacked = np.column_stack([read("FIELD_ID"), read("TIME"), read("INTERVAL")])
        # Rows of one integration repeat their triple; dropping each row equal
        # to the one before leaves about one row per integration for np.unique.
        changed = np.ones(len(stacked), dtype=bool)
        changed[1:] = np.any(stacked[1:] != stacked[:-1], axis=1)
        triples.append(np.unique(stacked[changed], axis=0))
        scans.append(np.unique(read("SCAN_NUMBER")))
        states.append(np.unique(read("STATE_ID")))
    return {
        "triples": np.unique(np.concatenate(triples), axis=0),
        "scans": np.unique(np.concatenate(scans)),
        "states": np.unique(np.concatenate(states)),
    }


def extract_time_and_scans(tb: table, field_names: list[str], ms_path: Path) -> dict[str, Any]:
    """Times, time on source, scans and intents from one pass over the scalar columns.

    TIME is the midpoint of an integration and INTERVAL its length, so the
    observation runs from t_min - INTERVAL(t_min)/2 to t_max + INTERVAL(t_max)/2.
    Every distinct INTERVAL is reported: averaged or concatenated data mix
    them, so the first row's is not the observation's (#43).

    Time on field f: T_f = sum of INTERVAL over the distinct TIME values of
    rows of field f. Assumes one INTERVAL per (field, TIME), true unless
    baselines were averaged differently; when a pair has two, T_f would
    count both, so the answer is None instead.
    """
    keys = _distinct_keys(tb)
    triples = keys["triples"]
    fields, times, intervals = triples[:, 0].astype(int), triples[:, 1], triples[:, 2]
    first, last = float(times.min()), float(times.max())
    result: dict[str, Any] = {
        "number_of_timesteps": len(np.unique(times)),
        "time_range": (mjd_seconds_to_datetime(first), mjd_seconds_to_datetime(last)),
        "integration_times_s": [float(value) for value in np.unique(intervals)],
        "total_observation_time_s": (last + float(intervals[times == last].max()) / 2.0)
        - (first - float(intervals[times == first].max()) / 2.0),
        "number_of_scans": len(keys["scans"]) if "SCAN_NUMBER" in tb.colnames() else None,
        "state_ids": [int(state) for state in keys["states"]]
        if "STATE_ID" in tb.colnames()
        else [],
        "scan_intents": [],
        "time_on_source_s": None,
    }
    if "INTERVAL" in tb.colnames() and "FIELD_ID" in tb.colnames():
        pairs = np.unique(triples[:, :2], axis=0)
        if len(pairs) == len(triples):
            totals: dict[str, float] = {}
            for field_id in np.unique(fields):
                index = int(field_id)
                name = field_names[index] if index < len(field_names) else f"field {index}"
                totals[name] = float(intervals[fields == field_id].sum())
            result["time_on_source_s"] = totals
    result["scan_intents"] = _intents(ms_path, result["state_ids"])
    return result


def _intents(ms_path: Path, state_ids: list[int]) -> list[str]:
    """The OBS_MODE of the STATE rows the main table uses."""
    state_path = ms_path / "STATE"
    if not state_ids or not state_path.exists():
        return []
    with table(str(state_path), ack=False) as state_table:
        if "OBS_MODE" not in state_table.colnames() or state_table.nrows() == 0:
            return []
        modes = state_table.getcol("OBS_MODE")
    intents = {str(modes[state]) for state in state_ids if 0 <= state < len(modes)}
    return sorted(intent for intent in intents if intent.strip())


def extract_uv_info(tb: table) -> dict[str, Any]:
    """Physical length range of the baselines that hold data, in metres.

    Read from ANTENNA positions over the distinct cross-correlation pairs in
    the main table, so it is exact and covers every row. A physical length
    bounds every projection of it, so the maximum gives the finest
    resolution the array reaches at any hour angle, not this observation's
    uv extent.
    """
    if not {"ANTENNA1", "ANTENNA2"} <= set(tb.colnames()):
        return {"baseline_lengths_m": None, "uv_range_m": None}
    with table(tb.getkeyword("ANTENNA"), ack=False) as antennas:
        if "POSITION" not in antennas.colnames() or antennas.nrows() == 0:
            return {"baseline_lengths_m": None, "uv_range_m": None}
        positions = antennas.getcol("POSITION")
    with taql("select distinct ANTENNA1, ANTENNA2 from $tb where ANTENNA1 != ANTENNA2") as pairs:
        if pairs.nrows() == 0:
            return {"baseline_lengths_m": None, "uv_range_m": None}
        antenna1 = pairs.getcol("ANTENNA1")
        antenna2 = pairs.getcol("ANTENNA2")
    lengths = np.linalg.norm(positions[antenna1] - positions[antenna2], axis=1)
    return {
        "baseline_lengths_m": (float(np.min(lengths)), float(np.max(lengths))),
        "uv_range_m": _uv_range(tb),
    }


_UVW_CHUNK_ROWS = 1_000_000


def _uv_range(tb: table) -> tuple[float, float] | None:
    """Shortest and longest projected uv distance sqrt(u^2 + v^2) over every
    cross-correlation row, in metres: this observation's coverage, w left out.

    Read in chunks of rows (UVW is three numbers a row) rather than by a TaQL
    expression, which evaluates row by row and is about twenty times slower.
    """
    if not {"UVW", "ANTENNA1", "ANTENNA2"} <= set(tb.colnames()):
        return None
    shortest = math.inf
    longest = -math.inf
    for start in range(0, tb.nrows(), _UVW_CHUNK_ROWS):
        uvw = tb.getcol("UVW", startrow=start, nrow=_UVW_CHUNK_ROWS)
        cross = tb.getcol("ANTENNA1", startrow=start, nrow=_UVW_CHUNK_ROWS) != tb.getcol(
            "ANTENNA2", startrow=start, nrow=_UVW_CHUNK_ROWS
        )
        if not np.any(cross):
            continue
        distances = np.hypot(uvw[cross, 0], uvw[cross, 1])
        shortest = min(shortest, float(np.min(distances)))
        longest = max(longest, float(np.max(distances)))
    return (shortest, longest) if longest >= 0 else None


def read_history_table(ms_path: Path) -> dict[str, Any]:
    hist_path = ms_path / "HISTORY"
    if not hist_path.exists():
        return {"history_summary": [], "casa_version": None}

    tb = table(str(hist_path), ack=False)
    try:
        history_summary: list[str] = []
        casa_version: str | None = None
        n_hist = min(10, tb.nrows())
        if n_hist > 0 and "MESSAGE" in tb.colnames():
            messages = tb.getcol("MESSAGE", startrow=max(0, tb.nrows() - n_hist), nrow=n_hist)
            history_summary = [msg for msg in messages if msg.strip()]
            for msg in messages:
                lowered = msg.lower()
                if "version" in lowered or "casa" in lowered:
                    casa_version = msg.strip()
                    break
        return {"history_summary": history_summary, "casa_version": casa_version}
    finally:
        tb.close()
