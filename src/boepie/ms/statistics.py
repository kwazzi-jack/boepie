"""Statistics that read a MeasurementSet's array columns: flags and visibilities.

Every statistic is exact over the whole column unless the caller asks for
an estimate. Flag fractions are counted by TaQL inside casacore. Amplitude
and noise statistics read the visibilities through dask-ms in row chunks of
at most ``CHUNK_CELLS`` cells, so memory is bounded by a few chunks however
large the column; each pass over the column keeps only counts, sums and
histograms. ``max_rows`` and ``max_channels`` turn a statistic into an
estimate from blocks of rows spread over the table and channels spread over
each spectral window, and the answer says so.

Estimators, with the conditions they need:

- Flagged fraction of a group g: phi_g = N_flagged / N_cells over every
  cell of its rows, a cell flagged when FLAG or its row's FLAG_ROW is set.
- Median: the mean of the values of rank (n - 1) // 2 and n // 2 (0-based)
  among the n values, as numpy's. Found exactly by radix selection: each
  float64 maps to an unsigned 64-bit key in the same order, and each pass
  counts the keys of one bracket in 65536 bins and keeps the bin holding
  the rank, until the bracket holds at most ``COLLECT_LIMIT`` values (then
  read and sorted) or one key. At most four counting passes per median.
- Robust rms of values x: 1.4826 * median|x - median(x)|, equal to the
  standard deviation when x is Gaussian, and insensitive to a minority of
  outliers (RFI, a bad baseline).
- Noise per visibility from consecutive integrations V_k, V_{k+1} of one
  baseline, channel and correlation: sigma = robust_rms(d) / sqrt(2), with
  d the real and imaginary parts of V_{k+1} - V_k. Assumes the sky changes
  negligibly over one integration and the noise is independent between
  integrations with equal variance. A pair counts only when neither cell
  is flagged, both rows are of the same field and scan, and the second
  starts within 1.5 integrations of the first.

Values that are not finite are left out of amplitude and noise; ``cells``
counts the values used.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import dask.array as da
import numpy as np
from casacore.tables import table, taql
from dask.base import compute
from dask.delayed import delayed
from daskms import xds_from_ms

type Statistic = Literal["flags", "amplitude", "noise"]
type Grouping = Literal["field", "spw", "scan", "antenna", "correlation"]
type FloatArray = np.ndarray[tuple[int], np.dtype[np.float64]]
type Kind = Literal["amplitude", "noise"]
type SearchKey = tuple[Kind, str]

# A chunk of at most this many cells per array: 16 MB of complex64.
CHUNK_CELLS = 2_000_000
# Values gathered into memory to finish one median: 32 MB of float64.
COLLECT_LIMIT = 4_000_000
# Threads computing chunks at once. Each holds about 230 MB of temporaries
# for a chunk of CHUNK_CELLS; measured on 48,000 rows x 1024 cells (warm):
# 2 threads 6.95 s 660 MB, 4 threads 5.32 s 1054 MB, 8 threads 5.26 s 1608 MB.
_THREADS = 4
_BIN_BITS = 16
_BLOCKS = 16
_ROBUST_RMS_PER_MAD = 1.4826


@dataclass(frozen=True)
class Record:
    """One answer row: a statistic of one column over one group."""

    statistic: str
    column: str
    group: str
    value: float
    unit: str
    cells: int
    rows_read: int
    rows_total: int


@dataclass(frozen=True)
class Labels:
    """Names for the main table's indices, read from its subtables."""

    fields: list[str]
    antennas: list[str]
    spw_of_description: list[int]
    correlations_of_description: list[list[str]]

    def field(self, index: int) -> str:
        return self.fields[index] if 0 <= index < len(self.fields) else str(index)

    def antenna(self, index: int) -> str:
        return self.antennas[index] if 0 <= index < len(self.antennas) else str(index)

    def spw(self, description: int) -> int:
        spws = self.spw_of_description
        return spws[description] if 0 <= description < len(spws) else description

    def correlations(self, description: int, count: int) -> list[str]:
        known = self.correlations_of_description
        names = known[description] if 0 <= description < len(known) else []
        return names if len(names) == count else [str(index) for index in range(count)]


_CORRELATION_NAMES = {
    1: "I", 2: "Q", 3: "U", 4: "V", 5: "RR", 6: "RL", 7: "LR", 8: "LL",
    9: "XX", 10: "XY", 11: "YX", 12: "YY",
}  # fmt: skip


def read_labels(ms_path: Path) -> Labels:
    def column(name: str, column_name: str) -> list[Any]:
        path = ms_path / name
        if not path.exists():
            return []
        with table(str(path), ack=False) as subtable:
            if column_name not in subtable.colnames() or subtable.nrows() == 0:
                return []
            return list(subtable.getcol(column_name))

    polarizations = [
        [_CORRELATION_NAMES.get(int(code), str(code)) for code in codes]
        for codes in column("POLARIZATION", "CORR_TYPE")
    ]
    polarization_ids = [int(str(value)) for value in column("DATA_DESCRIPTION", "POLARIZATION_ID")]
    return Labels(
        fields=[str(name) for name in column("FIELD", "NAME")],
        antennas=[str(name) for name in column("ANTENNA", "NAME")],
        spw_of_description=[
            int(str(value)) for value in column("DATA_DESCRIPTION", "SPECTRAL_WINDOW_ID")
        ],
        correlations_of_description=[
            polarizations[index] if 0 <= index < len(polarizations) else []
            for index in polarization_ids
        ],
    )


def robust_rms(samples: FloatArray) -> float:
    """1.4826 * median|x - median(x)|: the standard deviation of Gaussian x."""
    centre = float(np.median(samples))
    return _ROBUST_RMS_PER_MAD * float(np.median(np.abs(samples - centre)))


# -- Flags: exact ------------------------------------------------------------


def _flagged_expression(main: table) -> str:
    return "(FLAG || FLAG_ROW)" if "FLAG_ROW" in main.colnames() else "FLAG"


def _grouped_counts(main: table, key: str, where: str = "") -> dict[int, tuple[int, int]]:
    flagged = _flagged_expression(main)
    with taql(
        f"select {key} as KEY, gsum(ntrue({flagged})) as NFLAGGED, "
        f"gsum(nelements(FLAG)) as NCELLS from $main {where} groupby {key}"
    ) as counts:
        return {
            int(key_value): (int(flagged_cells), int(cells))
            for key_value, flagged_cells, cells in zip(
                counts.getcol("KEY"),
                counts.getcol("NFLAGGED"),
                counts.getcol("NCELLS"),
                strict=True,
            )
        }


def flag_fractions(main: table, by: list[Grouping], labels: Labels) -> list[Record]:
    """Exact flagged fractions of the whole MS and of each group asked for.

    An antenna's fraction counts every cross-correlation row it is in, as
    ANTENNA1 or ANTENNA2; autocorrelations are left out of it.
    """
    rows = int(main.nrows())
    flagged = _flagged_expression(main)
    totals: dict[str, tuple[int, int]] = {}
    with taql(
        f"select gsum(ntrue({flagged})) as NFLAGGED, gsum(nelements(FLAG)) as NCELLS from $main"
    ) as whole:
        totals["all"] = (int(whole.getcell("NFLAGGED", 0)), int(whole.getcell("NCELLS", 0)))

    def add(label: str, counts: tuple[int, int]) -> None:
        previous = totals.get(label, (0, 0))
        totals[label] = (previous[0] + counts[0], previous[1] + counts[1])

    for grouping in by:
        if grouping == "field":
            for index, counts in _grouped_counts(main, "FIELD_ID").items():
                add(f"field={labels.field(index)}", counts)
        elif grouping == "scan":
            for index, counts in _grouped_counts(main, "SCAN_NUMBER").items():
                add(f"scan={index}", counts)
        elif grouping == "spw":
            for index, counts in _grouped_counts(main, "DATA_DESC_ID").items():
                add(f"spw={labels.spw(index)}", counts)
        elif grouping == "antenna":
            for key in ("ANTENNA1", "ANTENNA2"):
                cross = "where ANTENNA1 != ANTENNA2"
                for index, counts in _grouped_counts(main, key, cross).items():
                    add(f"antenna={labels.antenna(index)}", counts)
        else:
            with taql(
                f"select DATA_DESC_ID as KEY, gsums(ntrues({flagged}, 0)) as NFLAGGED, "
                f"gsum(nelements(FLAG)) as NCELLS from $main groupby DATA_DESC_ID"
            ) as per_description:
                for description, flagged_cells, cells in zip(
                    per_description.getcol("KEY"),
                    per_description.getcol("NFLAGGED"),
                    per_description.getcol("NCELLS"),
                    strict=True,
                ):
                    per_correlation = np.ravel(flagged_cells)
                    names = labels.correlations(int(description), len(per_correlation))
                    for name, count in zip(names, per_correlation, strict=True):
                        add(f"correlation={name}", (int(count), int(cells) // len(names)))
    return [
        Record("flagged_fraction", "FLAG", label, counts[0] / counts[1] if counts[1] else 0.0,
               "fraction", counts[1], rows, rows)
        for label, counts in totals.items()
    ]  # fmt: skip


# -- Visibilities: exact over whole columns, or estimated on request ----------


@dataclass(frozen=True)
class ReadNote:
    """What an amplitude or noise statistic read, for the answer's comment line."""

    rows_read: int
    rows_total: int
    blocks: int
    channels: list[tuple[int, int]]

    @property
    def exact(self) -> bool:
        whole_band = all(read == total for read, total in self.channels)
        return self.rows_read == self.rows_total and whole_band

    def words(self) -> str:
        if self.rows_read == self.rows_total:
            rows = f"read all {self.rows_total} rows"
        else:
            share = self.rows_read / self.rows_total if self.rows_total else 0.0
            rows = (
                f"read {self.rows_read} of {self.rows_total} rows ({share:.1%}) "
                f"in {self.blocks} blocks spread over the table"
            )
        channel_words = ", ".join(f"{read} of {total} channels" for read, total in self.channels)
        verdict = "exact" if self.exact else "an estimate from the rows and channels read"
        return f"{rows}, {channel_words}, cross-correlations only, {verdict}"


def visibility_columns(main: table) -> list[str]:
    """The main table's complex array columns: the ones holding visibilities."""
    names: list[str] = []
    for name in main.colnames():
        description = main.getcoldesc(name)
        value_type = str(description.get("valueType", "")).lower()
        if value_type in {"complex", "fcomplex", "dcomplex"} and description.get("ndim", 0) != 0:
            names.append(name)
    return names


def column_unit(main: table, column: str) -> str:
    keywords = main.getcolkeywords(column)
    units = keywords.get("QuantumUnits") or keywords.get("UNIT")
    if isinstance(units, (list, tuple)) and units:
        return str(units[0])
    if isinstance(units, str) and units:
        return units
    return "undeclared"


def _block_starts(rows: int, budget: int) -> Iterator[tuple[int, int]]:
    """(start, count) of up to _BLOCKS blocks spread evenly from the first row
    to the last, together ``budget`` rows. Rows are in baseline-then-time
    order, so a block of at least two rows holds consecutive integrations of
    a baseline for the noise estimate."""
    if rows <= budget:
        yield 0, rows
        return
    smallest = min(rows, 2)
    blocks = max(1, min(_BLOCKS, budget // smallest))
    size = max(smallest, budget // blocks)
    for start in np.linspace(0, rows - size, blocks).astype(int):
        yield int(start), size


@dataclass(frozen=True)
class _ChunkInputs:
    """What one row chunk's values are and which groups they belong to; the
    chunk's numpy blocks travel beside it."""

    kind: Kind
    constant_labels: dict[str, str]
    correlation_names: list[str]


def _values_of(kind: Kind, visibilities: np.ndarray, usable: np.ndarray) -> FloatArray:
    """The usable cells' values. For noise ``visibilities`` holds each pair as
    (later, earlier) on its last axis, and only usable pairs are subtracted:
    a flagged cell may hold anything, NaN or infinity included."""
    chosen = visibilities[usable]
    if kind == "amplitude":
        values = np.abs(chosen).astype(np.float64)
    else:
        with np.errstate(invalid="ignore", over="ignore"):
            difference = chosen[:, 0] - chosen[:, 1]
        values = np.concatenate([difference.real, difference.imag]).astype(np.float64)
    finite: FloatArray = values[np.isfinite(values)]
    return finite


def _groups_of_chunk(
    inputs: _ChunkInputs,
    groupings: Sequence[Grouping],
    antenna_names: Callable[[int], str],
    visibilities: np.ndarray,
    usable: np.ndarray,
    antenna1: np.ndarray,
    antenna2: np.ndarray,
) -> Iterator[tuple[str, FloatArray]]:
    """Each group label of this chunk with its values; a value is in "all" and
    in one group of each grouping, or two for an antenna (either end)."""
    yield "all", _values_of(inputs.kind, visibilities, usable)
    for grouping in groupings:
        if grouping in inputs.constant_labels:
            yield inputs.constant_labels[grouping], _values_of(inputs.kind, visibilities, usable)
        elif grouping == "antenna":
            for antenna in np.unique(np.concatenate([antenna1, antenna2])):
                rows = (antenna1 == antenna) | (antenna2 == antenna)
                values = _values_of(inputs.kind, visibilities[rows], usable[rows])
                yield f"antenna={antenna_names(int(antenna))}", values
        elif grouping == "correlation":
            for index, name in enumerate(inputs.correlation_names):
                values = _values_of(inputs.kind, visibilities[:, :, index], usable[:, :, index])
                yield f"correlation={name}", values


def _order_keys(values: FloatArray) -> np.ndarray:
    """float64 -> uint64 in the same order: flip every bit of a negative, the
    sign bit of a non-negative."""
    bits = values.view(np.uint64)
    sign = np.uint64(1 << 63)
    keys: np.ndarray = np.where(bits & sign, ~bits, bits | sign)
    return keys


def _value_of_key(key: int) -> float:
    sign = 1 << 63
    bits = key ^ sign if key & sign else ~key & ((1 << 64) - 1)
    return float(np.array([bits], dtype=np.uint64).view(np.float64)[0])


@dataclass
class _Summary:
    count: int = 0
    total: float = 0.0
    smallest: float = math.inf
    largest: float = -math.inf

    def add(self, values: FloatArray) -> None:
        if values.size:
            self.count += int(values.size)
            self.total += float(values.sum())
            self.smallest = min(self.smallest, float(values.min()))
            self.largest = max(self.largest, float(values.max()))


@dataclass
class _MedianSearch:
    """Radix selection of the median of n values, transformed to |x - centre|
    when ``centre`` is set. ``low`` and ``high`` bound the keys still in play,
    inclusive; ``below`` counts the values whose key is under ``low``."""

    count: int
    low: int
    high: int
    centre: float | None = None
    below: int = 0
    inside: int = 0
    collecting: bool = False
    result: float | None = None

    @property
    def shift(self) -> int:
        return max(0, (self.high - self.low).bit_length() - _BIN_BITS)

    def transform(self, values: FloatArray) -> FloatArray:
        if self.centre is None:
            return values
        shifted: FloatArray = np.abs(values - self.centre)
        return shifted

    def narrow(self, counts: np.ndarray) -> None:
        """Keep the bin that holds rank (count - 1) // 2."""
        cumulative = np.cumsum(counts)
        target = (self.count - 1) // 2 - self.below
        index = int(np.searchsorted(cumulative, target, side="right"))
        if index:
            self.below += int(cumulative[index - 1])
        shift = self.shift
        self.low += index << shift
        self.high = min(self.high, self.low + (1 << shift) - 1)
        self.inside = int(counts[index])
        self.collecting = self.inside <= COLLECT_LIMIT or self.low == self.high

    def finish(self, inside: FloatArray, above: float) -> None:
        """The two middle ranks from the bracket's values, or from its one key."""
        lower_rank = (self.count - 1) // 2 - self.below
        upper_rank = self.count // 2 - self.below
        if self.inside > COLLECT_LIMIT:
            lower = _value_of_key(self.low)
            upper = lower if upper_rank < self.inside else above
        else:
            ordered = np.sort(inside)
            lower = float(ordered[lower_rank])
            upper = float(ordered[upper_rank]) if upper_rank < ordered.size else above
        self.result = (lower + upper) / 2.0


type _PassResult = dict[SearchKey, Any]


def _reduce_chunk(
    step: str,
    searches: dict[SearchKey, _MedianSearch],
    groupings: Sequence[Grouping],
    antenna_names: Callable[[int], str],
    inputs: _ChunkInputs,
    visibilities: np.ndarray,
    usable: np.ndarray,
    antenna1: np.ndarray,
    antenna2: np.ndarray,
) -> _PassResult:
    """One chunk's share of one pass: summaries, bin counts, or a bracket's values."""
    found: _PassResult = {}
    groups = _groups_of_chunk(
        inputs, groupings, antenna_names, visibilities, usable, antenna1, antenna2
    )
    for label, values in groups:
        key: SearchKey = (inputs.kind, label)
        if step == "summary":
            summary = _Summary()
            summary.add(values)
            found[key] = summary
            continue
        search = searches.get(key)
        if search is None or search.result is not None:
            continue
        keys = _order_keys(search.transform(values))
        inside = (keys >= search.low) & (keys <= search.high)
        if step == "histogram":
            bins = ((keys[inside] - np.uint64(search.low)) >> np.uint64(search.shift)).astype(
                np.int64
            )
            span = ((search.high - search.low) >> search.shift) + 1
            found[key] = np.bincount(bins, minlength=span)
        else:
            above = keys > search.high
            transformed = search.transform(values)
            smallest_above = float(transformed[above].min()) if above.any() else math.inf
            kept = transformed[inside] if search.inside <= COLLECT_LIMIT else transformed[:0]
            found[key] = (kept, smallest_above)
    return found


def _run_pass(
    step: str,
    searches: dict[SearchKey, _MedianSearch],
    chunks: list[tuple[_ChunkInputs, Any, Any, Any, Any]],
    groupings: Sequence[Grouping],
    antenna_names: Callable[[int], str],
) -> list[_PassResult]:
    tasks = [
        delayed(_reduce_chunk)(step, searches, groupings, antenna_names, inputs, *blocks)
        for inputs, *blocks in chunks
    ]
    results: tuple[_PassResult, ...] = compute(*tasks, num_workers=_THREADS)
    return list(results)


def _exact_medians(
    searches: dict[SearchKey, _MedianSearch],
    chunks: list[tuple[_ChunkInputs, Any, Any, Any, Any]],
    groupings: Sequence[Grouping],
    antenna_names: Callable[[int], str],
) -> None:
    """Narrow every search, all in the same passes, until each has its median."""
    while any(search.result is None for search in searches.values()):
        pending = {key: search for key, search in searches.items() if search.result is None}
        counting = {key: search for key, search in pending.items() if not search.collecting}
        if counting:
            totals: dict[SearchKey, np.ndarray] = {}
            for part in _run_pass("histogram", counting, chunks, groupings, antenna_names):
                for key, counts in part.items():
                    totals[key] = counts if key not in totals else totals[key] + counts
            for key, search in counting.items():
                span = ((search.high - search.low) >> search.shift) + 1
                search.narrow(totals.get(key, np.zeros(span, dtype=np.int64)))
            continue
        kept: dict[SearchKey, list[FloatArray]] = {key: [] for key in pending}
        above: dict[SearchKey, float] = dict.fromkeys(pending, math.inf)
        for part in _run_pass("collect", pending, chunks, groupings, antenna_names):
            for key, (values, smallest_above) in part.items():
                kept[key].append(values)
                above[key] = min(above[key], smallest_above)
        for key, search in pending.items():
            search.finish(np.concatenate(kept[key]), above[key])


def _open_datasets(ms_path: Path, main: table, column: str) -> list[Any]:
    """One dataset per field, spectral window and scan, cross-correlations only,
    rows in baseline-then-time order, row chunks of at most CHUNK_CELLS cells."""
    widest = int(np.prod(main.getcell(column, 0).shape))
    sizes: list[int] = []
    for subtable, name in (("SPECTRAL_WINDOW", "NUM_CHAN"), ("POLARIZATION", "NUM_CORR")):
        path = ms_path / subtable
        if not path.exists():
            break
        with table(str(path), ack=False) as described:
            if not described.nrows() or name not in described.colnames():
                break
            sizes.append(int(np.max(described.getcol(name))))
    if len(sizes) == 2:
        widest = max(widest, sizes[0] * sizes[1])
    wanted = [column, "FLAG", "ANTENNA1", "ANTENNA2", "TIME", "INTERVAL"]
    if "FLAG_ROW" in main.colnames():
        wanted.append("FLAG_ROW")
    datasets: list[Any] = xds_from_ms(
        str(ms_path),
        columns=wanted,
        group_cols=["FIELD_ID", "DATA_DESC_ID", "SCAN_NUMBER"],
        index_cols=["ANTENNA1", "ANTENNA2", "TIME"],
        taql_where="ANTENNA1 != ANTENNA2",
        chunks={"row": max(2, CHUNK_CELLS // max(1, widest))},
    )
    return datasets


def _delayed_rows(array: da.Array, row_chunks: tuple[int, ...]) -> list[Any]:
    aligned = array.rechunk((row_chunks, *(-1 for _ in array.shape[1:])))
    return list(aligned.to_delayed().ravel())


@dataclass
class _Reading:
    chunks: list[tuple[_ChunkInputs, Any, Any, Any, Any]] = field(default_factory=list)
    rows_read: int = 0
    rows_total: int = 0
    blocks: int = 0
    channels: list[tuple[int, int]] = field(default_factory=list)


def _read_plan(
    ms_path: Path,
    main: table,
    column: str,
    statistics: Sequence[Statistic],
    by: Sequence[Grouping],
    labels: Labels,
    max_rows: int | None,
    max_channels: int | None,
) -> _Reading:
    """The delayed chunks every pass computes, and what they cover."""
    reading = _Reading()
    datasets = _open_datasets(ms_path, main, column)
    total_rows = sum(int(dataset.sizes["row"]) for dataset in datasets)
    reading.rows_total = total_rows
    for dataset in datasets:
        rows = int(dataset.sizes["row"])
        if rows == 0:
            continue
        description = int(dataset.attrs["DATA_DESC_ID"])
        constant_labels = {
            "field": f"field={labels.field(int(dataset.attrs['FIELD_ID']))}",
            "spw": f"spw={labels.spw(description)}",
            "scan": f"scan={int(dataset.attrs['SCAN_NUMBER'])}",
        }
        visibilities = dataset[column].data
        flags = dataset.FLAG.data
        if "FLAG_ROW" in dataset:
            flags = flags | dataset.FLAG_ROW.data[:, None, None]
        arrays = {
            "visibilities": visibilities,
            "usable": ~flags,
            "antenna1": dataset.ANTENNA1.data,
            "antenna2": dataset.ANTENNA2.data,
            "time": dataset.TIME.data,
            "interval": dataset.INTERVAL.data,
        }
        if max_rows is not None:
            share = max(1, round(max_rows * rows / total_rows))
            pieces = list(_block_starts(rows, min(share, rows)))
            reading.blocks += len(pieces)
            chosen = np.concatenate([np.arange(start, start + count) for start, count in pieces])
            arrays = {name: array[chosen] for name, array in arrays.items()}
        channel_count = int(visibilities.shape[1])
        stride = 1 if max_channels is None else max(1, math.ceil(channel_count / max_channels))
        if stride > 1:
            for name in ("visibilities", "usable"):
                arrays[name] = arrays[name][:, ::stride, :]
        read_channels = len(range(0, channel_count, stride))
        if (read_channels, channel_count) not in reading.channels:
            reading.channels.append((read_channels, channel_count))
        reading.rows_read += int(arrays["antenna1"].shape[0])

        correlation_names = labels.correlations(description, int(visibilities.shape[2]))
        sources: list[tuple[Kind, Any, Any, Any, Any]] = []
        if "amplitude" in statistics:
            sources.append(
                ("amplitude", arrays["visibilities"], arrays["usable"],
                 arrays["antenna1"], arrays["antenna2"])
            )  # fmt: skip
        if "noise" in statistics and arrays["antenna1"].shape[0] > 1:
            antenna1, antenna2, time = arrays["antenna1"], arrays["antenna2"], arrays["time"]
            paired = (
                (antenna1[1:] == antenna1[:-1])
                & (antenna2[1:] == antenna2[:-1])
                & (time[1:] > time[:-1])
                & (time[1:] - time[:-1] <= 1.5 * arrays["interval"][:-1])
            )
            usable = arrays["usable"]
            sources.append(
                (
                    "noise",
                    da.stack([arrays["visibilities"][1:], arrays["visibilities"][:-1]], axis=-1),
                    usable[1:] & usable[:-1] & paired[:, None, None],
                    antenna1[1:],
                    antenna2[1:],
                )
            )
        for kind, values, usable_cells, first, second in sources:
            row_chunks = tuple(int(size) for size in values.chunks[0])
            inputs = _ChunkInputs(kind, constant_labels, correlation_names)
            reading.chunks.extend(
                (inputs, *blocks)
                for blocks in zip(
                    _delayed_rows(values, row_chunks),
                    _delayed_rows(usable_cells, row_chunks),
                    _delayed_rows(first, row_chunks),
                    _delayed_rows(second, row_chunks),
                    strict=True,
                )
            )
    return reading


def visibility_statistics(
    ms_path: Path,
    main: table,
    column: str,
    unit: str,
    statistics: Sequence[Statistic],
    by: Sequence[Grouping],
    labels: Labels,
    max_rows: int | None = None,
    max_channels: int | None = None,
) -> tuple[list[Record], ReadNote]:
    """Amplitude and noise statistics of ``column``: exact over every
    cross-correlation row and channel, or estimated from the rows and
    channels ``max_rows`` and ``max_channels`` allow."""
    reading = _read_plan(ms_path, main, column, statistics, by, labels, max_rows, max_channels)
    note = ReadNote(reading.rows_read, reading.rows_total, reading.blocks, reading.channels)
    if not reading.chunks:
        return [], note

    summaries: dict[SearchKey, _Summary] = {}
    for part in _run_pass("summary", {}, reading.chunks, by, labels.antenna):
        for key, summary in part.items():
            merged = summaries.setdefault(key, _Summary())
            merged.count += summary.count
            merged.total += summary.total
            merged.smallest = min(merged.smallest, summary.smallest)
            merged.largest = max(merged.largest, summary.largest)
    summaries = {key: summary for key, summary in summaries.items() if summary.count}

    def search_for(summary: _Summary, centre: float | None) -> _MedianSearch:
        if centre is None:
            low, high = summary.smallest, summary.largest
        else:
            low, high = 0.0, max(summary.largest - centre, centre - summary.smallest)
        bounds = _order_keys(np.array([low, high], dtype=np.float64))
        search = _MedianSearch(summary.count, int(bounds[0]), int(bounds[1]), centre)
        search.inside = summary.count
        search.collecting = summary.count <= COLLECT_LIMIT or search.low == search.high
        return search

    medians = {key: search_for(summary, None) for key, summary in summaries.items()}
    _exact_medians(medians, reading.chunks, by, labels.antenna)
    deviations = {key: search_for(summaries[key], search.result) for key, search in medians.items()}
    _exact_medians(deviations, reading.chunks, by, labels.antenna)

    records: list[Record] = []
    for key in sorted(summaries, key=lambda key: (key[0] != "amplitude", key[1] != "all")):
        kind, label = key
        summary = summaries[key]
        median = medians[key].result or 0.0
        robust = _ROBUST_RMS_PER_MAD * (deviations[key].result or 0.0)
        if kind == "amplitude":
            values = [
                ("amplitude_mean", summary.total / summary.count),
                ("amplitude_median", median),
                ("amplitude_robust_rms", robust),
            ]
        else:
            values = [("noise_per_visibility", robust / math.sqrt(2.0))]
        records.extend(
            Record(statistic, column, label, value, unit, summary.count,
                   note.rows_read, note.rows_total)
            for statistic, value in values
        )  # fmt: skip
    return records, note
