"""Converters from `NWB <https://www.nwb.org/>`_ objects to :mod:`torch_brain.data`.

They raise :obj:`NWBConversionError` when the file does not say clearly what the data
means, instead of guessing.
"""

__all__ = [
    "NWBConversionError",
    "convert_electrical_series",
    "convert_intervals",
    "convert_subject",
    "convert_timeseries",
    "convert_units",
]

# Drives the generated API reference; see docs/source/api_reference.py.
__api_ref__ = {
    "description": None,
    "sections": [{"autosummary": __all__}],
}

from collections.abc import Collection

import numpy as np
from hdmf.common import DynamicTable, DynamicTableRegion, VectorIndex
from pynwb import NWBFile, TimeSeries
from pynwb.ecephys import ElectricalSeries
from pynwb.epoch import TimeIntervals

from torch_brain.data import (
    ArrayDict,
    Interval,
    IrregularTimeSeries,
    RegularTimeSeries,
    SubjectDescription,
)

from .dandi import extract_subject_from_nwb

_MAX_DURATION = 7 * 24 * 3600.0


class NWBConversionError(ValueError):
    r"""An NWB object cannot be converted without guessing what it means."""


def convert_subject(nwbfile: NWBFile) -> SubjectDescription:
    r"""Extract the subject's ``id``, ``species`` and ``sex``.

    Args:
        nwbfile: An open NWB file handle

    Raises:
        NWBConversionError: If the subject, its id or its species is missing.
    """
    subject = nwbfile.subject
    if subject is None or not subject.subject_id or not subject.species:
        raise NWBConversionError("The file has no subject, subject_id or species")
    return extract_subject_from_nwb(nwbfile)


def convert_units(
    nwbfile: NWBFile,
    *,
    skip: Collection[str] = (),
    sort: bool = False,
) -> tuple[IrregularTimeSeries, ArrayDict]:
    r"""Extract the spikes and the units table.

    ``spikes`` has ``timestamps`` and ``unit_index``. ``units`` has ``id`` (as strings),
    ``count``, and the other columns of the table. If each unit has exactly one
    electrode, its columns are added with the prefix ``electrode_``, along with
    ``electrode_row``, its position in the electrodes table.

    ``obs_intervals`` is not converted. The domain of ``spikes`` is the range of the spike
    times: set ``spikes.domain`` if they were only detected in part of the recording.

    Args:
        nwbfile: An open NWB file handle
        skip: Columns to leave out. Use ``"electrodes"`` to leave out all of the
            electrode information.
        sort: Sort units whose spike times are not in order, instead of raising.
            Only use it after checking that the clock was not reset. Defaults to
            :obj:`False`.

    Raises:
        NWBConversionError: If there are no spike times, if they go backward or do not
            look like seconds, or if a column cannot be converted.
    """
    table = nwbfile.units
    if table is None or "spike_times" not in table.colnames:
        raise NWBConversionError("The file has no spike times")
    column = table["spike_times"]
    counts = np.diff(np.asarray(column.data[:], dtype=np.int64), prepend=0)
    timestamps = np.asarray(column.target.data[:], dtype=np.float64)
    unit_index = np.repeat(np.arange(len(counts)), counts)
    if len(timestamps) == 0:
        raise NWBConversionError("The units have no spikes")

    _check_seconds(timestamps, "spike_times")
    backward = (np.diff(timestamps) < 0) & (np.diff(unit_index) == 0)
    if backward.any() and not sort:
        raise NWBConversionError(
            f"spike_times goes backward in {len(np.unique(unit_index[1:][backward]))} of "
            f"{len(counts)} units, by up to {-np.diff(timestamps)[backward].min():.4g} s. "
            "If the clock was not reset, pass sort=True"
        )

    # electrode_group holds objects; the group name is in the electrodes table
    skip = {"spike_times", "obs_intervals", "electrode_group", *skip}
    columns = _convert_columns(table, skip=skip | {"electrodes"})
    if "electrodes" in table.colnames and "electrodes" not in skip:
        columns |= _convert_unit_electrodes(table, skip)

    _check_names(columns, ArrayDict, ("id", "count"))
    units = ArrayDict(id=np.asarray(table.id[:]).astype("U"), count=counts, **columns)
    spikes = IrregularTimeSeries(timestamps=timestamps, unit_index=unit_index)
    spikes.sort()
    return spikes, units


def convert_intervals(
    table: TimeIntervals,
    *,
    timekeys: Collection[str] | None = None,
    skip: Collection[str] = (),
) -> Interval:
    r"""Convert a table of intervals, such as ``nwbfile.trials``.

    Columns that hold times must be registered as timekeys, or they are not shifted when
    the data is sliced. NWB does not mark them, so by default a numeric column with
    ``time`` in its name is registered if its values fall inside of their own interval.
    If they do not (e.g. a reaction time), ``timekeys`` is required.

    The standard ``timeseries`` column, which references other objects, is left out.

    Args:
        table: Table with ``start_time`` and ``stop_time``, which become ``start`` and
            ``end``
        timekeys: Names of all columns that hold times. Can be empty.
            Defaults to finding them as described above.
        skip: Columns to leave out

    Raises:
        NWBConversionError: If intervals overlap or have missing times, if it is unclear
            whether a column holds times, or if a column cannot be converted.
    """
    start = np.asarray(table["start_time"].data[:], dtype=np.float64)
    end = np.asarray(table["stop_time"].data[:], dtype=np.float64)
    if not (np.isfinite(start).all() and np.isfinite(end).all()):
        raise NWBConversionError(f"{table.name}: some start or stop times are missing")
    if (end < start).any():
        raise NWBConversionError(f"{table.name}: some intervals end before they start")

    skip = {"start_time", "stop_time", "timeseries", *skip}
    columns = _convert_columns(table, skip=skip)
    if timekeys is None:
        timekeys = [
            name for name, x in columns.items() if _holds_times(name, x, start, end)
        ]
    elif missing := set(timekeys) - set(columns):
        raise NWBConversionError(f"{table.name}: no such columns: {sorted(missing)}")

    order = np.argsort(start, kind="stable")
    if (end[order][:-1] > start[order][1:]).any():
        raise NWBConversionError(f"{table.name}: some intervals overlap")
    _check_names(columns, Interval, ("start", "end"))
    return Interval(
        start=start[order],
        end=end[order],
        timekeys=list(timekeys),
        **{name: x[order] for name, x in columns.items()},
    )


def convert_timeseries(
    series: TimeSeries, name: str = "data", *, scale: bool = True
) -> RegularTimeSeries | IrregularTimeSeries:
    r"""Convert a series with one value, or one row, per time point.

    The result is a :obj:`RegularTimeSeries` if the file gives a rate, and an
    :obj:`IrregularTimeSeries` if it gives timestamps, whose domain also covers any gaps.
    The type does not depend on the timestamps, since it could then differ between the
    recordings of a brainset. All of the data is loaded in memory.

    Args:
        series: The series to convert
        name: Name of the data in the result (default ``"data"``)
        scale: Apply the ``conversion`` and ``offset`` of the file, which gives values in
            ``series.unit``. Defaults to :obj:`True`.

    Raises:
        NWBConversionError: If the times go backward, do not look like seconds or do not
            match the data, if the rate looks like a sampling period, or if the data is
            not numeric.
    """
    data = series.data
    if not hasattr(data, "dtype") or not hasattr(data, "shape"):
        data = np.asarray(data)
    if data.dtype.kind not in "biuf":
        raise NWBConversionError(f"{series.name}: data of type {data.dtype}")
    if len(data.shape) == 0 or 0 in data.shape:
        raise NWBConversionError(f"{series.name}: no data")

    if series.rate is not None:
        _check_rate(series, len(data))
    elif series.timestamps is None:
        raise NWBConversionError(f"{series.name}: neither rate nor timestamps")
    else:
        timestamps = np.asarray(series.timestamps[:], dtype=np.float64)
        if len(timestamps) != len(data):
            raise NWBConversionError(
                f"{series.name}: {len(timestamps)} timestamps for data of shape {data.shape}"
            )
        _check_seconds(timestamps, series.name)
        if (np.diff(timestamps) < 0).any():
            raise NWBConversionError(
                f"{series.name}: timestamps go backward, by up to "
                f"{-np.diff(timestamps).min():.4g} s"
            )

    values = data[:]
    if scale:
        values = _scale(series, values)
    if series.rate is not None:
        return RegularTimeSeries(
            sampling_rate=float(series.rate),
            domain_start=float(series.starting_time or 0.0),
            **{name: values},
        )
    return IrregularTimeSeries(timestamps=timestamps, domain="auto", **{name: values})


def convert_electrical_series(
    series: ElectricalSeries,
    name: str = "signal",
    *,
    skip: Collection[str] = (),
) -> tuple[RegularTimeSeries | IrregularTimeSeries, ArrayDict]:
    r"""Convert an electrical series, such as LFP, and its electrodes.

    The signal keeps its original values, since they are often int16 and would take twice
    the space in volts. Multiply by ``channels.volts_per_count`` and add
    ``channels.volts_offset`` to get volts. All of the data is loaded in memory.

    Args:
        series: The series to convert
        name: Name of the data in the result (default ``"signal"``)
        skip: Columns of the electrodes table to leave out

    Returns:
        The signal, and its channels with the columns of the electrodes table

    Raises:
        NWBConversionError: As in :func:`convert_timeseries`, or if the electrodes do not
            match the channels.
    """
    n_channels = series.data.shape[1] if len(series.data.shape) > 1 else 1
    rows = np.asarray(series.electrodes.data[:], dtype=np.int64)
    if len(rows) != n_channels:
        raise NWBConversionError(
            f"{series.name}: {len(rows)} electrodes for {n_channels} channels"
        )
    factor = np.full(n_channels, _check_conversion(series)[0])
    if series.channel_conversion is not None:
        factor = factor * np.asarray(series.channel_conversion[:], dtype=np.float64)

    table = series.electrodes.table
    columns = _convert_columns(table, rows=rows, skip={"group", *skip})
    _check_names(columns, ArrayDict, ("id", "volts_per_count", "volts_offset"))
    channels = ArrayDict(
        id=np.asarray(table.id[:])[rows].astype("U"),
        volts_per_count=factor,
        volts_offset=np.full(n_channels, _check_conversion(series)[1]),
        **columns,
    )
    return convert_timeseries(series, name, scale=False), channels


def _check_seconds(timestamps: np.ndarray, name: str) -> None:
    if len(timestamps) == 0 or not np.isfinite(timestamps).all():
        raise NWBConversionError(f"{name}: times are missing")
    duration = timestamps.max() - timestamps.min()
    if duration > _MAX_DURATION:
        raise NWBConversionError(
            f"{name}: times span {duration / 86400:.0f} days, they may not be in seconds"
        )


def _check_rate(series: TimeSeries, n_samples: int) -> None:
    rate = float(series.rate)
    if not (np.isfinite(rate) and rate > 0):
        raise NWBConversionError(f"{series.name}: rate is {rate}")
    end = float(series.starting_time or 0.0) + n_samples / rate
    other_end = _last_time(series.get_ancestor("NWBFile"))
    if rate < 1 and other_end is not None and end > 10 * other_end:
        raise NWBConversionError(
            f"{series.name}: with a rate of {rate:g} Hz it ends at {end:.0f} s, but the "
            f"rest of the file at {other_end:.0f} s. The rate may be a sampling period"
        )


def _last_time(nwbfile: NWBFile | None) -> float | None:
    """Latest time among the trials, the epochs and the last spike of each unit."""
    if nwbfile is None:
        return None
    times = [
        np.asarray(table["stop_time"].data[:], dtype=np.float64)
        for table in (nwbfile.trials, nwbfile.epochs)
        if table is not None
    ]
    units = nwbfile.units
    if units is not None and "spike_times" in units.colnames:
        ends = np.unique(units["spike_times"].data[:]).astype(np.int64)
        spike_times = units["spike_times"].target.data
        times.append(np.array([spike_times[i - 1] for i in ends if i > 0]))
    times = np.concatenate([np.empty(0), *times])
    times = times[np.isfinite(times)]
    return float(times.max()) if len(times) else None


def _check_conversion(series: TimeSeries) -> tuple[float, float]:
    conversion, offset = float(series.conversion), float(series.offset)
    if not (np.isfinite(conversion) and np.isfinite(offset)) or conversion == 0:
        raise NWBConversionError(
            f"{series.name}: conversion is {conversion} and offset is {offset}"
        )
    return conversion, offset


def _scale(series: TimeSeries, values: np.ndarray) -> np.ndarray:
    conversion, offset = _check_conversion(series)
    if (conversion, offset) == (1.0, 0.0):
        return values
    if values.dtype.kind == "b":
        raise NWBConversionError(f"{series.name}: conversion of boolean data")
    dtype = np.float32 if values.dtype.itemsize <= 2 else np.float64
    if values.dtype.kind == "f":
        dtype = values.dtype
    return (values * conversion + offset).astype(dtype)


def _convert_columns(
    table: DynamicTable, *, skip: Collection[str], rows: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    return {
        name: _convert_column(table, name)[slice(None) if rows is None else rows]
        for name in table.colnames
        if name not in skip
    }


def _convert_column(table: DynamicTable, name: str) -> np.ndarray:
    """The column as an array with one entry per row."""
    column, label = table[name], f"{table.name}.{name}"
    hint = "Leave it out with `skip`, and convert it separately if needed"
    if isinstance(column, VectorIndex):
        if isinstance(column.target, (VectorIndex, DynamicTableRegion)):
            raise NWBConversionError(f"{label} is nested. {hint}")
        lengths = np.diff(np.asarray(column.data[:], dtype=np.int64), prepend=0)
        if len(np.unique(lengths)) != 1 or lengths[0] == 0:
            raise NWBConversionError(
                f"{label} does not have the same number of values in each row. {hint}"
            )
        values = np.asarray(column.target.data[:])
        values = values.reshape(len(lengths), lengths[0], *values.shape[1:])
    else:
        values = np.asarray(column.data[:])

    if values.dtype.kind == "u":
        return values.astype(np.int64)
    if values.dtype.kind in "OSU" and values.dtype.names is None:
        flat = [x.decode() if isinstance(x, bytes) else x for x in values.ravel()]
        if not all(isinstance(x, str) and x.isascii() for x in flat):
            raise NWBConversionError(
                f"{label} has values that are not ASCII strings. {hint}"
            )
        return np.array(flat, dtype="U").reshape(values.shape)
    if values.dtype.kind not in "bif":
        raise NWBConversionError(f"{label} is of type {values.dtype}. {hint}")
    return values


def _convert_unit_electrodes(
    table: DynamicTable, skip: Collection[str]
) -> dict[str, np.ndarray]:
    column = table["electrodes"]
    region = column
    if isinstance(column, VectorIndex):
        region = column.target
        if (np.diff(np.asarray(column.data[:], dtype=np.int64), prepend=0) != 1).any():
            raise NWBConversionError(
                "Some units do not have exactly one electrode. Leave them out with "
                'skip=["electrodes"], and convert them separately if needed'
            )
    rows = np.asarray(region.data[:], dtype=np.int64)
    electrodes = region.table
    # `skip` is for unit columns, or for electrode columns with their prefix
    prefix = "electrode_"
    skip = {"group", *(x.removeprefix(prefix) for x in skip if x.startswith(prefix))}
    columns = _convert_columns(electrodes, rows=rows, skip=skip)
    return {
        "electrode_row": rows,
        "electrode_id": np.asarray(electrodes.id[:])[rows],
        **{f"{prefix}{name}": x for name, x in columns.items()},
    }


def _check_names(
    names: Collection[str], cls: type[ArrayDict], reserved: Collection[str]
) -> None:
    for name in names:
        if name in reserved or name.startswith("_") or hasattr(cls, name):
            raise NWBConversionError(
                f"Column name {name!r} is reserved. Leave it out with `skip`, and add it "
                "with another name if needed"
            )


def _holds_times(name: str, x: np.ndarray, start: np.ndarray, end: np.ndarray) -> bool:
    if "time" not in name.lower() or x.dtype.kind not in "if":
        return False
    shape = (-1, *[1] * (x.ndim - 1))
    valid = np.isfinite(x)
    inside = (x >= start.reshape(shape)) & (x <= end.reshape(shape))
    # With only a few values, durations could be inside by chance
    if valid.sum() >= 5 and inside[valid].mean() > 0.95:
        return True
    raise NWBConversionError(
        f"Cannot tell if column {name!r} holds times. List all of the columns that do in "
        "`timekeys`"
    )
