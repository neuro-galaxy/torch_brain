import datetime

import numpy as np
import pytest
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.ecephys import ElectricalSeries
from pynwb.file import Subject

from torch_brain.data import IrregularTimeSeries, RegularTimeSeries
from torch_brain.utils.nwb import (
    NWBConversionError,
    convert_electrical_series,
    convert_intervals,
    convert_subject,
    convert_timeseries,
    convert_units,
)


@pytest.fixture
def nwbfile():
    return NWBFile(
        session_description="synthetic",
        identifier="test",
        session_start_time=datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc),
    )


def _add_electrodes(nwbfile, locations):
    group = nwbfile.create_electrode_group(
        name="probe", description="", location="", device=nwbfile.create_device("dev")
    )
    for location in locations:
        nwbfile.add_electrode(group=group, location=location)


def _add_trials(nwbfile, n=6, **columns):
    for name, values in columns.items():
        kwargs = {"index": True} if isinstance(values[0], list) else {}
        nwbfile.add_trial_column(name=name, description="", **kwargs)
    for i in range(n):
        row = {name: values[i] for name, values in columns.items()}
        nwbfile.add_trial(start_time=float(i), stop_time=i + 0.9, **row)
    return nwbfile.trials


def _series(**kwargs):
    kwargs = {"data": np.arange(10.0), "unit": "m", **kwargs}
    return TimeSeries(name="x", **kwargs)


def test_subject(nwbfile):
    with pytest.raises(NWBConversionError, match="no subject"):
        convert_subject(nwbfile)
    nwbfile.subject = Subject(subject_id="Rat1", species="Rattus norvegicus", sex="M")
    subject = convert_subject(nwbfile)
    assert (subject.id, subject.species, subject.sex) == (
        "rat1",
        "Rattus norvegicus",
        "M",
    )


def test_units_with_electrodes(nwbfile):
    _add_electrodes(nwbfile, ["CA1", "CA3"])
    nwbfile.add_unit_column(name="quality", description="")
    nwbfile.add_unit(spike_times=[0.1, 5.5], electrodes=[1], quality="good")
    nwbfile.add_unit(spike_times=[], electrodes=[0], quality="mua")
    nwbfile.add_unit(spike_times=[0.2, 0.3], electrodes=[1], quality="good")
    spikes, units = convert_units(nwbfile)
    np.testing.assert_array_equal(spikes.timestamps, [0.1, 0.2, 0.3, 5.5])
    np.testing.assert_array_equal(spikes.unit_index, [0, 2, 2, 0])
    assert units.id.tolist() == ["0", "1", "2"]
    assert units.count.tolist() == [2, 0, 2]
    assert units.quality.tolist() == ["good", "mua", "good"]
    assert units.electrode_row.tolist() == [1, 0, 1]
    assert units.electrode_location.tolist() == ["CA3", "CA1", "CA3"]


def test_units_with_several_electrodes(nwbfile):
    _add_electrodes(nwbfile, ["CA1", "CA3"])
    nwbfile.add_unit(spike_times=[0.1], electrodes=[0, 1])
    with pytest.raises(NWBConversionError, match="exactly one electrode"):
        convert_units(nwbfile)
    _, units = convert_units(nwbfile, skip=["electrodes"])
    assert units.keys() == ["id", "count"]


def test_units_with_backward_spike_times(nwbfile):
    nwbfile.add_unit(spike_times=[1.0, 2.0, 0.5])
    nwbfile.add_unit(spike_times=[0.1])  # going back between units is fine
    with pytest.raises(NWBConversionError, match="backward in 1 of 2 units"):
        convert_units(nwbfile)
    spikes, _ = convert_units(nwbfile, sort=True)
    np.testing.assert_array_equal(spikes.timestamps, [0.1, 0.5, 1.0, 2.0])


def test_units_without_spikes(nwbfile):
    with pytest.raises(NWBConversionError, match="no spike times"):
        convert_units(nwbfile)


def test_intervals_register_time_columns(nwbfile):
    go = np.arange(6) + 0.5
    table = _add_trials(nwbfile, go_time=go, code=np.arange(6, dtype=np.uint8))
    trials = convert_intervals(table)
    assert set(trials.timekeys()) == {"start", "end", "go_time"}
    assert trials.code.dtype == np.int64
    np.testing.assert_allclose(trials.slice(2.0, 3.0).go_time, [0.5])


def test_intervals_ambiguous_time_column(nwbfile):
    table = _add_trials(nwbfile, reaction_time=np.full(6, 0.3))
    with pytest.raises(NWBConversionError, match="'reaction_time' holds times"):
        convert_intervals(table)
    trials = convert_intervals(table, timekeys=[])
    np.testing.assert_allclose(trials.slice(2.0, 3.0).reaction_time, [0.3])
    with pytest.raises(NWBConversionError, match="no such columns"):
        convert_intervals(table, timekeys=["go_time"])


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        ({"targets": [[1.0] * (i + 1) for i in range(6)]}, "same number of values"),
        ({"note": ["é"] * 6}, "not ASCII"),
        ({"split": ["train"] * 6}, "reserved"),
    ],
)
def test_intervals_unsupported_column(nwbfile, columns, match):
    table = _add_trials(nwbfile, **columns)
    with pytest.raises(NWBConversionError, match=match):
        convert_intervals(table)
    assert len(convert_intervals(table, skip=list(columns))) == 6


@pytest.mark.parametrize(
    ("start", "stop", "match"),
    [(0.5, 2.0, "overlap"), (3.0, np.nan, "missing"), (3.0, 2.0, "before they start")],
)
def test_intervals_invalid(nwbfile, start, stop, match):
    nwbfile.add_trial(start_time=0.0, stop_time=1.0)
    nwbfile.add_trial(start_time=start, stop_time=stop)
    with pytest.raises(NWBConversionError, match=match):
        convert_intervals(nwbfile.trials)


def test_timeseries_with_rate():
    x = convert_timeseries(
        _series(rate=10.0, starting_time=2.0, conversion=0.5, offset=1.0), name="pos"
    )
    assert isinstance(x, RegularTimeSeries)
    assert x.sampling_rate == 10.0 and x.domain.start[0] == 2.0
    np.testing.assert_allclose(x.pos[:3], [1.0, 1.5, 2.0])


def test_timeseries_with_timestamps():
    t = np.arange(10) / 10
    x = convert_timeseries(_series(timestamps=t, conversion=0.5), scale=False)
    assert isinstance(x, IrregularTimeSeries)
    np.testing.assert_array_equal(x.timestamps, t)
    np.testing.assert_array_equal(x.data, np.arange(10))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"timestamps": np.r_[np.arange(9.0), 1.0]}, "backward"),
        ({"timestamps": np.r_[np.arange(9.0), np.nan]}, "missing"),
        ({"timestamps": np.arange(10) * 1e6}, "seconds"),
        ({"rate": 1.0, "conversion": 0.0}, "conversion"),
        ({"rate": 1.0, "data": np.zeros((0, 2))}, "no data"),
        ({"rate": 1.0, "data": ["a", "b"]}, "type"),
    ],
)
def test_timeseries_invalid(kwargs, match):
    with pytest.raises(NWBConversionError, match=match):
        convert_timeseries(_series(**kwargs))


def test_timeseries_transposed():
    series = _series(timestamps=np.arange(10.0))
    # pynwb only warns about this when it reads a file
    series.fields["data"] = np.zeros((2, 10))
    with pytest.raises(NWBConversionError, match="10 timestamps for data of shape"):
        convert_timeseries(series)


def test_timeseries_with_period_as_rate(nwbfile):
    nwbfile.add_unit(spike_times=[0.1, 20.0])
    nwbfile.add_acquisition(_series(rate=0.02, data=np.zeros(1000)))
    with pytest.raises(NWBConversionError, match="may be a sampling period"):
        convert_timeseries(nwbfile.acquisition["x"])


def test_electrical_series_from_file(nwbfile, tmp_path):
    _add_electrodes(nwbfile, ["CA1", "CA3", "DG"])
    data = np.arange(300, dtype=np.int16).reshape(100, 3)
    nwbfile.add_acquisition(
        ElectricalSeries(
            name="lfp",
            data=data,
            electrodes=nwbfile.create_electrode_table_region([2, 0, 1], ""),
            rate=100.0,
            conversion=1e-6,
            channel_conversion=[1.0, 2.0, 1.0],
        )
    )
    with NWBHDF5IO(tmp_path / "x.nwb", "w") as io:
        io.write(nwbfile)
    with NWBHDF5IO(tmp_path / "x.nwb", "r") as io:
        lfp, channels = convert_electrical_series(io.read().acquisition["lfp"])
    assert lfp.sampling_rate == 100.0 and lfp.signal.dtype == np.int16
    np.testing.assert_array_equal(lfp.signal, data)
    assert channels.id.tolist() == ["2", "0", "1"]
    assert channels.location.tolist() == ["DG", "CA1", "CA3"]
    np.testing.assert_allclose(channels.volts_per_count, [1e-6, 2e-6, 1e-6])
