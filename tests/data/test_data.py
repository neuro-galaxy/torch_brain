import copy
import logging
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from torch_brain.data import (
    ArrayDict,
    Data,
    Interval,
    IrregularTimeSeries,
    RegularTimeSeries,
)
from torch_brain.data._lazy_ops import _LazyOps, _UnresolvedLazyOps


@pytest.fixture
def test_filepath(request):
    tmpfile = tempfile.NamedTemporaryFile(suffix=".h5", delete=False)
    filepath = tmpfile.name

    def finalizer():
        tmpfile.close()
        # clean up the temporary file after the test
        if os.path.exists(filepath):
            os.remove(filepath)

    request.addfinalizer(finalizer)
    return filepath


def test_data():
    data = Data(
        session_id="session_0",
        domain=Interval.from_list([(0, 3)]),
        spikes=IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
            unit_index=[0, 0, 1, 0, 1, 2],
            waveforms=np.zeros((6, 48)),
            domain="auto",
        ),
        lfp=RegularTimeSeries(
            raw=np.zeros((1000, 3)),
            sampling_rate=250.0,
        ),
        units=ArrayDict(
            id=["unit01", "unit02", "unit03"],
            brain_region=["M1", "M1", "PMd"],
        ),
        trials=Interval(
            start=[0.0, 1.0, 2.0],
            end=[1.0, 2.0, 3.0],
            go_cue_time=[0.5, 1.5, 2.5],
            drifting_gratings_dir=[0, 45, 90],
        ),
        drifting_gratings_imgs=np.zeros((8, 3, 32, 32)),
    )

    assert data.keys() == [
        "session_id",
        "spikes",
        "lfp",
        "units",
        "trials",
        "drifting_gratings_imgs",
    ]

    data = data.slice(1.0, 3.0)
    assert data.absolute_start == 1.0

    assert ["session_id", "spikes", "lfp", "units", "trials", "drifting_gratings_imgs"]

    assert len(data.spikes) == 3
    np.testing.assert_allclose(data.spikes.timestamps, np.array([1.1, 1.2, 1.3]))
    np.testing.assert_allclose(data.spikes.unit_index, np.array([0, 1, 2]))

    assert len(data.lfp) == 500

    assert len(data.trials) == 2
    np.testing.assert_allclose(data.trials.start, np.array([0, 1]))

    data = data.slice(0.4, 1.4)
    assert data.absolute_start == 1.4


def test_data_copy():
    data = Data(
        session_id="session_0",
        domain=Interval.from_list([(0, 3)]),
        some_numpy_array=[1, 2, 3],
        spikes=IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
            unit_index=[0, 0, 1, 0, 1, 2],
            waveforms=np.zeros((6, 48)),
            domain="auto",
        ),
        lfp=RegularTimeSeries(
            raw=np.zeros((1000, 3)),
            sampling_rate=250.0,
        ),
        units=ArrayDict(
            id=["unit01", "unit02", "unit03"],
            brain_region=["M1", "M1", "PMd"],
        ),
        trials=Interval(
            start=[0.0, 1.0, 2.0],
            end=[1.0, 2.0, 3.0],
            go_cue_time=[0.5, 1.5, 2.5],
            drifting_gratings_dir=[0, 45, 90],
        ),
        drifting_gratings_imgs=np.zeros((8, 3, 32, 32)),
    )

    ### test copy
    data_copy = copy.copy(data)
    data_copy.some_numpy_array[0] = 10
    # this is a shallow copy, so the original object should be modified
    assert data.some_numpy_array[0] == 10

    data_copy.spikes.unit_index[0] = 2
    # this is a shallow copy, so the original object should be modified
    assert data.spikes.unit_index[0] == 2

    data_copy.spikes.unit_index = np.array([0, 0, 0, 0, 0, 0])
    # the unit_index variable is not shared between the two objects
    assert data.spikes.unit_index[0] == 2

    ### test deepcopy
    data_deepcopy = copy.deepcopy(data)
    data_deepcopy.some_numpy_array[1] = 20
    # this is a deep copy, so the original object should not be modified
    assert data.some_numpy_array[1] == 2

    data_deepcopy.spikes.unit_index[1] = 2
    # this is a deep copy, so the original object should not be modified
    assert data.spikes.unit_index[1] == 0


def test_lazy_data_copy(test_filepath):
    data = Data(
        session_id="session_0",
        domain=Interval.from_list([(0, 3)]),
        some_numpy_array=[1, 2, 3],
        spikes=IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
            unit_index=[0, 0, 1, 0, 1, 2],
            waveforms=np.zeros((6, 48)),
            domain="auto",
        ),
        lfp=RegularTimeSeries(
            raw=np.zeros((750, 3)),
            sampling_rate=250.0,
        ),
        units=ArrayDict(
            id=["unit01", "unit02", "unit03"],
            brain_region=["M1", "M1", "PMd"],
        ),
        trials=Interval(
            start=[0.0, 1.0, 2.0],
            end=[1.0, 2.0, 3.0],
            go_cue_time=[0.5, 1.5, 2.5],
            drifting_gratings_dir=[0, 45, 90],
        ),
        drifting_gratings_imgs=np.zeros((8, 3, 32, 32)),
    )

    data.save(test_filepath)
    del data

    with Data.load(test_filepath, lazy=True) as data:
        assert isinstance(data.spikes.__dict__["unit_index"], h5py.Dataset)

        # this will copy all references to any h5py datasets
        data_copy = copy.copy(data)
        data_copy.some_numpy_array[0] = 10
        # TODO Data does not lazy load numpy arrays that are not wrapped in an
        # ArrayDict object, this will change in the future.
        # because some_numpy_array is not a h5py dataset, changing it will affect
        # the original object
        assert isinstance(data.__dict__["some_numpy_array"], np.ndarray)
        # this is a shallow copy, so the original object should be modified
        assert data.some_numpy_array[0] == 10

        assert isinstance(data.spikes.__dict__["unit_index"], h5py.Dataset)
        data_copy.spikes.unit_index[0] = 2
        assert isinstance(data.spikes.__dict__["unit_index"], h5py.Dataset)
        # this is a shallow copy, but the unit_index is a h5py dataset, so
        # the original object will not be modified
        assert data.spikes.unit_index[0] == 0

    del data

    with Data.load(test_filepath, lazy=True) as data:
        data_deepcopy = copy.deepcopy(data)
        data_deepcopy.some_numpy_array[0] = 10
        # this is a deep copy, so the original object should not be modified
        assert data.some_numpy_array[0] == 1

        data_deepcopy.spikes.unit_index[0] = 2
        # this is a deep copy, so the original object should not be modified
        assert data.spikes.unit_index[0] == 0


def test_data_absolute_start(test_filepath):
    data = Data(
        session_id="session_0",
        domain=Interval.from_list([(0, 3)]),
        some_numpy_array=[1, 2, 3],
        spikes=IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
            unit_index=[0, 0, 1, 0, 1, 2],
            waveforms=np.zeros((6, 48)),
            domain="auto",
        ),
        lfp=RegularTimeSeries(
            raw=np.zeros((1000, 3)),
            sampling_rate=250.0,
        ),
        units=ArrayDict(
            id=["unit01", "unit02", "unit03"],
            brain_region=["M1", "M1", "PMd"],
        ),
        trials=Interval(
            start=[0.0, 1.0, 2.0],
            end=[1.0, 2.0, 3.0],
            go_cue_time=[0.5, 1.5, 2.5],
            drifting_gratings_dir=[0, 45, 90],
        ),
        drifting_gratings_imgs=np.zeros((8, 3, 32, 32)),
    )

    data = data.slice(1.0, 3.0)

    data.save(test_filepath)
    del data

    with Data.load(test_filepath) as data:
        assert data.absolute_start == 1.0


def test_timeless_data(test_filepath):
    # when defining a Data object that has no time-based attributes, we do not need to
    # specify a domain
    subject = Data(
        id="jenkins",
        age=5.0,
        species="HUMAN",
        description="À89!ÜÞ",
        image=np.ones((32, 32, 3)),
    )

    # we cannot slice this object because it has no domain or time-based attributes
    with pytest.raises(ValueError):
        subject.slice(0.1, 0.2)

    subject.save(test_filepath)

    with Data.load(test_filepath) as subject_loaded:
        assert subject_loaded.id == "jenkins"
        assert subject_loaded.age == 5.0
        assert subject_loaded.species == "HUMAN"
        assert subject_loaded.description == "À89!ÜÞ"

        # TODO(mehdi) image is a numpy array so it should be lazy loaded
        # assert isinstance(data.__dict__["image"], h5py.Dataset)
        np.testing.assert_allclose(subject_loaded.image, np.ones((32, 32, 3)))

    del subject_loaded

    data = Data(
        subject=subject,
        spikes=IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
            unit_index=[0, 0, 1, 0, 1, 2],
            waveforms=np.zeros((6, 48)),
            domain="auto",
        ),
        domain=Interval(0.0, 3.0),
    )

    data.save(test_filepath)
    del data

    with Data.load(test_filepath) as data:
        assert data.subject.id == "jenkins"
        assert data.subject.age == 5.0
        assert data.subject.species == "HUMAN"
        np.testing.assert_allclose(data.subject.image, np.ones((32, 32, 3)))

        assert len(data.spikes) == 6
        np.testing.assert_allclose(
            data.spikes.timestamps, np.array([0.1, 0.2, 0.3, 2.1, 2.2, 2.3])
        )
        np.testing.assert_allclose(data.spikes.unit_index, np.array([0, 0, 1, 0, 1, 2]))


def test_precision(caplog):
    with caplog.at_level(logging.WARNING):
        spikes = IrregularTimeSeries(
            timestamps=np.array([0.1, 0.2, 0.3, 2.1, 2.2, 2.3], dtype=np.float64),
            unit_index=[0, 0, 1, 0, 1, 2],
            waveforms=np.zeros((6, 48)),
            domain="auto",
        )
    assert caplog.text == ""

    with caplog.at_level(logging.WARNING):
        spikes = IrregularTimeSeries(
            timestamps=np.array([0.1, 0.2, 0.3, 2.1, 2.2, 2.3], dtype=np.float16),
            unit_index=[0, 0, 1, 0, 1, 2],
            waveforms=np.zeros((6, 48)),
            domain="auto",
        )
    assert (
        f"timestamps is of type {spikes.timestamps.dtype} not of type float64."
        in caplog.text
    )

    with caplog.at_level(logging.WARNING):
        trials = Interval(
            start=[0, 1, 2],
            end=[1, 2, 3],
            go_cue_time=[0.5, 1.5, 2.5],
            drifting_gratings_dir=[0, 45, 90],
        )
        assert (
            f"start is of type {trials.start.dtype} not of type float64." in caplog.text
        )

    lfp = RegularTimeSeries(
        raw=np.zeros((1000, 3)),
        sampling_rate=250.0,
    )
    assert lfp.timestamps.dtype == np.float64


def test_unicode_arrays(test_filepath):
    unicode_array = np.array(["value%", "a.b-c/d_", "a\tb\nc"])

    a = ArrayDict(x=unicode_array)
    b = Interval(
        start=np.array([0.0, 1.0, 2.0]), end=np.array([1.0, 2.0, 3.0]), x=unicode_array
    )
    c = RegularTimeSeries(x=unicode_array, sampling_rate=10)
    d = IrregularTimeSeries(
        timestamps=np.array([0.0, 1.0, 2.0]), x=unicode_array, domain="auto"
    )

    data = Data(
        a_arraydict=a,
        b_intervals=b,
        c_timeseries=c,
        d_timeseries=d,
        domain=Interval(0.0, 3.0),
    )

    data.save(test_filepath)
    del data

    with Data.load(test_filepath, lazy=False) as data:
        np.testing.assert_array_equal(data.a_arraydict.x[:], unicode_array)
        np.testing.assert_array_equal(data.b_intervals.x[:], unicode_array)
        np.testing.assert_array_equal(data.c_timeseries.x[:], unicode_array)
        np.testing.assert_array_equal(data.d_timeseries.x[:], unicode_array)

    del data

    with Data.load(test_filepath, lazy=True) as lazy_data:
        np.testing.assert_array_equal(lazy_data.a_arraydict.x[:], unicode_array)
        np.testing.assert_array_equal(lazy_data.b_intervals.x[:], unicode_array)
        np.testing.assert_array_equal(lazy_data.c_timeseries.x[:], unicode_array)
        np.testing.assert_array_equal(lazy_data.d_timeseries.x[:], unicode_array)


def test_data_validate(test_filepath):
    data = Data(
        session_id="session_0",
        domain=Interval.from_list([(0, 4)]),
        spikes=IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
            unit_index=[0, 0, 1, 0, 1, 2],
            waveforms=np.zeros((6, 48)),
            domain="auto",
        ),
        lfp=RegularTimeSeries(
            raw=np.zeros((1000, 3)),
            sampling_rate=250.0,
        ),
        units=ArrayDict(
            id=["unit01", "unit02", "unit03"],
            brain_region=["M1", "M1", "PMd"],
        ),
        trials=Interval(
            start=[0.0, 1.0, 2.0],
            end=[1.0, 2.0, 3.0],
            go_cue_time=[0.5, 1.5, 2.5],
            drifting_gratings_dir=[0, 45, 90],
        ),
        drifting_gratings_imgs=np.zeros((8, 3, 32, 32)),
    )

    data.validate()

    data.save(test_filepath)

    data_invalid = copy.deepcopy(data)
    data_invalid.trials.is_sorted()
    data_invalid.trials.__dict__["start"] = np.array([0.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="start is not sorted"):
        data_invalid.validate()

    data_invalid = copy.deepcopy(data)
    data_invalid.spikes.__dict__["unit_index"] = np.append(
        data_invalid.spikes.unit_index, 2
    )
    with pytest.raises(ValueError, match="First dimensions of elements"):
        data_invalid.validate()

    data_invalid = copy.deepcopy(data)
    data_invalid.units.__dict__["id"] = np.append(data_invalid.units.id, "unit04")
    with pytest.raises(ValueError, match="First dimensions of elements"):
        data_invalid.validate()

    data_invalid = copy.deepcopy(data)
    data_invalid.lfp._sampling_rate = -1.0
    with pytest.raises(ValueError, match="strictly positive"):
        data_invalid.validate()

    data_invalid = copy.deepcopy(data)
    data_invalid._domain = Interval(np.array([0.0, 1.0]), np.array([2.0, 3.0]))
    with pytest.raises(ValueError, match="must not be overlapping"):
        data_invalid.validate()

    data_invalid = copy.deepcopy(data)
    data_invalid._domain = Interval(np.array([2.0, 0.0]), np.array([3.0, 1.0]))
    with pytest.raises(ValueError, match="should be sorted"):
        data_invalid.validate()

    data_invalid = copy.deepcopy(data)
    data_invalid.spikes.domain = Interval(0.0, 1.0)
    with pytest.raises(ValueError, match="3 out of 6 timestamps are outside"):
        data_invalid.validate()

    with Data.load(test_filepath) as loaded_data:
        loaded_data.validate()
        loaded_data.trials.__dict__["start"] = np.array([[0.0], [1.0], [2.0]])
        with pytest.raises(ValueError, match="must be 1D"):
            loaded_data.validate()

    del loaded_data

    with Data.load(test_filepath, lazy=True) as lazy_loaded_data:
        # timestamp_indices_1s are only checked while timestamps are not loaded
        spikes = lazy_loaded_data.spikes
        spikes._timestamp_indices_1s = np.append(
            spikes._timestamp_indices_1s, spikes.__dict__["timestamps"].shape[0] + 1
        )
        with pytest.raises(ValueError, match="out of bounds"):
            lazy_loaded_data.validate()

    with Data.load(test_filepath, lazy=True) as lazy_loaded_data:
        lazy_loaded_data.validate()
        timestamps = lazy_loaded_data.spikes.__dict__["timestamps"]
        lazy_loaded_data.spikes.__dict__["timestamps"] = timestamps[::-1]
        with pytest.raises(ValueError, match="Timestamps are not sorted"):
            lazy_loaded_data.validate()

    with Data.load(test_filepath, lazy=True) as lazy_loaded_data:
        mask = np.array([True, False, True, False, True, False])
        masked_spikes = lazy_loaded_data.spikes.select_by_mask(mask)
        masked_spikes._lazy_ops = replace(masked_spikes._lazy_ops, mask=mask[:5])
        with pytest.raises(ValueError, match="mask length 5 does not match"):
            masked_spikes.validate()

    with Data.load(test_filepath, lazy=True) as lazy_loaded_data:
        mask = np.array([True, False, True])
        masked_trials = lazy_loaded_data.trials.select_by_mask(mask)
        masked_trials._lazy_ops = replace(masked_trials._lazy_ops, mask=mask[:2])
        with pytest.raises(ValueError, match="mask length 2 does not match"):
            masked_trials.validate()

    with Data.load(test_filepath, lazy=True) as lazy_loaded_data:
        # loaded and file-backed arrays disagree on the length of the selection
        sliced_lfp = lazy_loaded_data.lfp.slice(1.0, 2.0)
        sliced_lfp.__dict__["extra"] = np.zeros(10)
        with pytest.raises(ValueError, match="First dimensions of elements"):
            sliced_lfp.validate()


def _mask_every_other(obj):
    return obj.select_by_mask(np.arange(len(obj)) % 2 == 0)


_MASK_OPS = [("mask",), ("validate", "mask")]
_SLICE_OPS = [("slice",), ("validate", "slice"), ("slice", "validate", "slice")]
_MIXED_OPS = [("mask", "slice"), ("slice", "mask")]
_LAZY_OPS_CASES = {
    "spikes": [(), *_MASK_OPS, *_SLICE_OPS, *_MIXED_OPS],
    "events": [(), *_MASK_OPS, *_SLICE_OPS, *_MIXED_OPS],
    "trials": [(), *_MASK_OPS, *_SLICE_OPS, *_MIXED_OPS],
    "epochs": [(), *_MASK_OPS, *_SLICE_OPS, *_MIXED_OPS],
    "lfp": [(), *_SLICE_OPS],  # cannot be masked
    "units": [(), *_MASK_OPS],  # cannot be sliced
}


@pytest.mark.parametrize("load_first", [False, True])
@pytest.mark.parametrize("load_after", [False, True])
@pytest.mark.parametrize(
    "name, ops",
    [(name, ops) for name, cases in _LAZY_OPS_CASES.items() for ops in cases],
)
def test_lazy_validate_after_ops(test_filepath, name, ops, load_first, load_after):
    """Valid lazy objects remain valid, whichever operations are pending on them."""
    times = np.arange(0.0, 10.0, 0.5)
    starts = np.arange(10.0)
    domain = Interval(0.0, 10.0)
    data = Data(
        spikes=IrregularTimeSeries(
            timestamps=times, a=np.arange(20), b=np.zeros((20, 2)), domain=domain
        ),
        # IrregularTimeSeries with only time key attrs
        events=IrregularTimeSeries(timestamps=times, domain=domain),
        lfp=RegularTimeSeries(a=np.arange(100), b=np.zeros((100, 2)), sampling_rate=10),
        units=ArrayDict(a=np.arange(4), b=np.array(["w", "x", "y", "z"])),
        trials=Interval(starts, starts + 1, a=np.arange(10), b=np.zeros((10, 2))),
        epochs=Interval(starts, starts + 1),
        domain=domain,
    )
    data.save(test_filepath)

    def apply_ops(obj):
        for op in ops:
            if op == "mask":
                obj = _mask_every_other(obj)
            elif op == "slice":
                obj = obj.slice(1.0, 8.0, reset_origin=False)
            else:
                obj.validate()
        return obj

    with Data.load(test_filepath, lazy=True) as lazy_data:
        obj = getattr(lazy_data, name)
        if load_first and "a" in obj.keys():
            obj.a  # noqa: B018
        obj = apply_ops(obj)
        if load_after and "a" in obj.keys():
            obj.a  # noqa: B018

        obj.validate()

        # validating must not change the data
        expected = apply_ops(getattr(data, name))
        for key in expected.keys():
            np.testing.assert_array_equal(getattr(obj, key), getattr(expected, key))


@pytest.mark.parametrize("name", ["spikes", "trials"])
def test_lazy_validate_resolves_pending_slice(test_filepath, name):
    starts = np.arange(10.0)
    data = Data(
        spikes=IrregularTimeSeries(
            timestamps=starts, a=np.arange(10), domain=Interval(0.0, 10.0)
        ),
        trials=Interval(starts, starts + 1, a=np.arange(10)),
        domain=Interval(0.0, 10.0),
    )
    data.save(test_filepath)

    with Data.load(test_filepath, lazy=True) as lazy_data:
        obj = getattr(lazy_data.slice(2.0, 5.0), name)
        assert isinstance(obj._lazy_ops, _UnresolvedLazyOps)

        obj.validate()
        assert isinstance(obj._lazy_ops, _LazyOps)
        assert obj._lazy_ops.start_end_idx == (2, 5)
        # other attributes remain lazy
        assert isinstance(obj.__dict__["a"], h5py.Dataset)
        np.testing.assert_array_equal(obj.a, [2, 3, 4])


@pytest.mark.parametrize(
    "start, end, is_within",
    [
        ([0.0], [10.0], True),
        ([1.0], [9.0], True),  # same as contained object
        ([0.0, 5.0], [5.0, 10.0], True),  # touching intervals
        ([1.0 + 1e-9], [9.0], True),  # within tolerance
        ([2.0], [10.0], False),
        ([0.0], [8.0], False),
        ([0.0, 6.0], [5.0, 10.0], False),  # contained object covers a gap
    ],
)
@pytest.mark.parametrize("name", ["irregular", "regular", "nested"])
def test_validate_contained_domains_warns(caplog, name, start, end, is_within):
    value = {
        "irregular": IrregularTimeSeries([1.0, 9.0], domain=Interval(1.0, 9.0)),
        "regular": RegularTimeSeries(
            x=np.zeros(800), sampling_rate=100.0, domain_start=1.0
        ),
        "nested": Data(domain=Interval(1.0, 9.0)),
    }[name]
    data = Data(domain=Interval(np.array(start), np.array(end)), **{name: value})

    with caplog.at_level(logging.WARNING):
        data.validate()
    if is_within:
        assert caplog.text == ""
    else:
        assert len(caplog.records) == 1
        assert f"domain of '{name}' extends beyond the domain" in caplog.text
        assert "may be intentional" in caplog.text


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("reset_origin", [False, True])
def test_validate_after_data_slice(test_filepath, caplog, lazy, reset_origin):
    starts = np.arange(10.0)
    data = Data(
        spikes=IrregularTimeSeries(starts, domain=Interval(0.0, 10.0)),
        lfp=RegularTimeSeries(x=np.zeros(100), sampling_rate=10.0),
        short_lfp=RegularTimeSeries(x=np.zeros(20), sampling_rate=10.0),
        trials=Interval(starts, starts + 1),
        nested=Data(
            lfp=RegularTimeSeries(x=np.zeros(100), sampling_rate=10.0),
            domain=Interval(0.0, 10.0),
        ),
        domain=Interval(0.0, 10.0),
    )
    data.save(test_filepath)

    with Data.load(test_filepath, lazy=lazy) as loaded_data:
        # slice off-grid for lfp, partway through trials, and after the end of short_lfp
        sliced = loaded_data.slice(3.33, 7.77, reset_origin=reset_origin)
        sliced.validate()
        sliced.slice(0.51, 2.22, reset_origin=reset_origin).validate()
    assert caplog.text == ""


def test_save_validates(test_filepath):
    os.remove(test_filepath)  # the fixture creates an empty file
    data = Data(
        spikes=IrregularTimeSeries([0.0, 1.0, 2.0]),
        domain=Interval(0.0, 2.0),
    )
    data_invalid = copy.deepcopy(data)
    data_invalid.spikes.domain = Interval(0.0, 1.0)
    with pytest.raises(ValueError, match="1 out of 3 timestamps are outside"):
        data_invalid.save(test_filepath)
    assert not os.path.exists(test_filepath)

    # an existing file is not overwritten by invalid data
    data.save(test_filepath)
    with pytest.raises(ValueError, match="1 out of 3 timestamps are outside"):
        data_invalid.save(test_filepath)
    with Data.load(test_filepath) as loaded_data:
        assert len(loaded_data.spikes) == 3


@pytest.mark.parametrize("name", ["spikes", "lfp", "units", "trials"])
def test_validate_unicode_keys(test_filepath, name):
    kwargs: dict[str, Any] = {
        "label": np.array(["a", "b"]),
        "raw_bytes": np.array([b"a", b"b"]),
        "value": np.array([1, 2]),
    }
    data = Data(
        spikes=IrregularTimeSeries([0.0, 1.0], **kwargs),
        lfp=RegularTimeSeries(sampling_rate=2.0, **kwargs),
        units=ArrayDict(**kwargs),
        trials=Interval([0.0, 0.5], [0.5, 1.0], **kwargs),
        domain=Interval(0.0, 1.0),
    )
    data.save(test_filepath)

    with Data.load(test_filepath, lazy=True) as lazy_data:
        obj = getattr(lazy_data, name)
        obj.validate()
        obj.label  # noqa: B018
        obj.validate()  # also valid once loaded

        obj._unicode_keys = ["label", "value"]
        with pytest.raises(ValueError, match="value must contain strings"):
            obj.validate()


@pytest.mark.parametrize(
    "train, valid, expected",
    [
        (([0.0], [6.0]), ([6.0], [10.0]), None),  # touching
        (([4.0, 0.0], [6.0, 2.0]), ([2.0], [4.0]), None),  # unsorted
        (([], []), ([2.0], [4.0]), None),
        (([0.0], [6.0]), ([5.0], [10.0]), "train_domain and valid_domain overlap"),
        (([0.0], [10.0]), ([4.0], [5.0]), "train_domain and valid_domain overlap"),
        (([0.0], [6.0]), ([6.0], [11.0]), "valid_domain extends beyond the domain"),
    ],
)
def test_validate_split_domains_warns(caplog, train, valid, expected):
    data = Data(domain=Interval(0.0, 10.0))
    data.train_domain = Interval(*(np.array(x, dtype=float) for x in train))
    data.valid_domain = Interval(*(np.array(x, dtype=float) for x in valid))

    with caplog.at_level(logging.WARNING):
        data.validate()
    if expected is None:
        assert caplog.text == ""
    else:
        assert len(caplog.records) == 1
        assert expected in caplog.text


def test_failed_save_keeps_existing_file(test_filepath, caplog):
    path = Path(test_filepath).resolve()
    Data(units=ArrayDict(id=["a", "b"])).save(path)

    # valid, but cannot be stored in an HDF5 file
    with pytest.raises(NotImplementedError, match="Unable to convert"):
        Data(units=ArrayDict(id=["é"])).save(path)
    assert f"Saving failed. No data was written to {path}" in caplog.text

    # no temporary files are left behind (their names start with the file's name)
    assert list(path.parent.glob(f"{path.name}*")) == [path]
    with Data.load(path) as data:
        np.testing.assert_array_equal(data.units.id, ["a", "b"])

    # successfully overwriting the file still works
    Data(units=ArrayDict(id=["c"])).save(path)
    assert list(path.parent.glob(f"{path.name}*")) == [path]
    with Data.load(path) as data:
        np.testing.assert_array_equal(data.units.id, ["c"])


def test_nested_attributes():
    data = Data(
        session_id="session_0",
        domain=Interval.from_list([(0, 3)]),
        spikes=IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
            waveforms=np.zeros((6, 48)),
            domain="auto",
        ),
        units=ArrayDict(
            id=["unit01", "unit02", "unit03"],
            brain_region=["M1", "M1", "PMd"],
        ),
    )

    # test get_nested_attribute
    out = data.get_nested_attribute("spikes.timestamps")
    np.testing.assert_allclose(out, data.spikes.timestamps)

    out = data.get_nested_attribute("units.id")
    for i, id in enumerate(out):
        assert id == data.units.id[i]

    # test has_nested_attribute
    assert data.has_nested_attribute("spikes.timestamps")
    assert data.has_nested_attribute("units.id")
    assert not data.has_nested_attribute("spikes.unit_index")

    # test that an error is raised if the attribute does not exist
    with pytest.raises(AttributeError):
        data.get_nested_attribute("spikes.unit_index")

    # test that it is possible to access attributes that are not nested
    assert data.get_nested_attribute("session_id") == "session_0"
    assert data.has_nested_attribute("session_id")


class TestSetNestedAttribute:
    @pytest.fixture
    def data(self):
        return Data(
            not_nested="not_nested_attrib",
            session=Data(id="session_0"),
            domain=Interval.from_list([(0, 3)]),
            spikes=IrregularTimeSeries(
                timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
                waveforms=np.zeros((6, 48)),
                domain="auto",
            ),
            units=ArrayDict(
                id=["unit01", "unit02", "unit03"],
                brain_region=["M1", "M1", "PMd"],
            ),
        )

    def test_changes_happen_inplace(self, data):
        data.set_nested_attribute("session.id", "new_session_id")
        assert data.session.id == "new_session_id"
        data.set_nested_attribute("not_nested", "new_not_nested_attrib")
        assert data.not_nested == "new_not_nested_attrib"

    def test_return_value(self, data):
        data_ret = data.set_nested_attribute("session.id", "new_session_id")
        assert id(data_ret) == id(data)

    def test_error_on_nonexistent_attrib(self, data):
        with pytest.raises(AttributeError):
            data.set_nested_attribute("non.existent", None)

    def test_create_new_attribute(self, data):
        # Set a string attribute that does not exist
        data.set_nested_attribute("session.new_attrib", "a_new_attribute")
        assert data.session.new_attrib == "a_new_attribute"

        # Set an array attribute that does not exist
        unit_index = np.random.randint(0, 3, len(data.spikes))
        data.set_nested_attribute("spikes.unit_index", unit_index)
        assert (data.spikes.unit_index == unit_index).all()

        new_attrib = np.array([1, 2, 3])
        data.set_nested_attribute("units.new_attrib", new_attrib)
        assert (data.units.new_attrib == new_attrib).all()

        # Validation should happen on object creation
        with pytest.raises(ValueError):
            data.set_nested_attribute(
                "spikes.unit_index2", np.arange(len(data.spikes) + 4)
            )
        with pytest.raises(ValueError):
            data.set_nested_attribute(
                "units.new_attrib2", np.arange(len(data.units) - 1)
            )

    def test_overwrite_type(self, data):
        # Test that we should be able to overwrite type of object being set
        data.set_nested_attribute("spikes", 0)
        assert data.spikes == 0


def test_data_has_nested_attribute_lazy(test_filepath):
    """Tests the Data.has_nested_attribute method with lazily loaded objects."""
    data_to_save = Data(
        session_id="session_lazy_hsna_test",
        some_numpy_array=[10, 20, 30],
        spikes=IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
            unit_index=[0, 0, 1, 0, 1, 2],
            domain="auto",
        ),
        units=ArrayDict(
            id=["u0_hsna", "u1_hsna"],
            type=["typeA_hsna", "typeB_hsna"],
        ),
        nested_data=Data(
            level2_attr="hello_nested_hsna",
            level2_array_dict=ArrayDict(l2_field=np.array([100, 200])),
            level2_primitive=42,
            domain=Interval(0.0, 1.0),
        ),
        domain=Interval(0.0, 3.0),
    )

    data_to_save.save(test_filepath)
    del data_to_save

    with Data.load(test_filepath, lazy=True) as lazy_data:
        # Pre-checks for laziness: ensure some attributes are indeed h5py.Dataset
        assert isinstance(lazy_data.spikes.__dict__["unit_index"], h5py.Dataset)
        assert isinstance(lazy_data.units.__dict__["id"], h5py.Dataset)
        assert isinstance(
            lazy_data.nested_data.level2_array_dict.__dict__["l2_field"], h5py.Dataset
        )

        # === Test existing paths ===
        assert lazy_data.has_nested_attribute("session_id")
        assert lazy_data.has_nested_attribute("some_numpy_array")
        assert lazy_data.has_nested_attribute("spikes")
        assert lazy_data.has_nested_attribute("spikes.unit_index")
        assert lazy_data.has_nested_attribute("units.id")
        assert lazy_data.has_nested_attribute("nested_data")
        assert lazy_data.has_nested_attribute("nested_data.level2_attr")
        assert lazy_data.has_nested_attribute("nested_data.level2_array_dict")
        assert lazy_data.has_nested_attribute("nested_data.level2_array_dict.l2_field")
        assert lazy_data.has_nested_attribute("nested_data.level2_primitive")

        # Check attributes remain lazy after has_nested_attribute calls
        assert isinstance(lazy_data.spikes.__dict__["unit_index"], h5py.Dataset), (
            "spikes.unit_index was loaded"
        )
        assert isinstance(lazy_data.units.__dict__["id"], h5py.Dataset), (
            "units.id was loaded"
        )
        assert isinstance(
            lazy_data.nested_data.level2_array_dict.__dict__["l2_field"], h5py.Dataset
        ), "nested_data.l2_array_dict.l2_field was loaded"

        # === Test non-existent paths (should return False) ===
        assert not lazy_data.has_nested_attribute("non_existent_toplevel")
        assert not lazy_data.has_nested_attribute("spikes.foo_bar_baz")
        assert not lazy_data.has_nested_attribute("units.id.deeper_false")
        assert not lazy_data.has_nested_attribute(
            "nested_data.level2_array_dict.l2_field.deeper_false_too"
        )
        assert not lazy_data.has_nested_attribute("nested_data.non_existent_attr")

        # === Test empty path ===
        assert not lazy_data.has_nested_attribute("")

        # === Test paths that should fail due to AttributeError on __dict__ access for primitives ===
        with pytest.raises(
            AttributeError, match="'str' object has no attribute '__dict__'"
        ):
            lazy_data.has_nested_attribute("session_id.foo")

        with pytest.raises(
            AttributeError, match="'numpy.ndarray' object has no attribute '__dict__'"
        ):
            lazy_data.has_nested_attribute("some_numpy_array.shape")
        with pytest.raises(
            AttributeError, match="'numpy.ndarray' object has no attribute '__dict__'"
        ):
            lazy_data.has_nested_attribute("some_numpy_array.foo")

        with pytest.raises(
            AttributeError, match="'numpy.int64' object has no attribute '__dict__'"
        ):
            lazy_data.has_nested_attribute("nested_data.level2_primitive.foo")


class TestDeleteNestedAttribute:
    @pytest.fixture
    def data(self):
        return Data(
            session_id="session_0",
            domain=Interval(0.0, 3.0),
            spikes=IrregularTimeSeries(
                timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
                unit_index=[0, 0, 1, 0, 1, 2],
                waveforms=np.zeros((6, 48)),
                # offset_time is a secondary time attribute registered as a timekey
                offset_time=[0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
                timekeys=["offset_time"],
                domain="auto",
            ),
            trials=Interval(
                start=[0.0, 1.0, 2.0],
                end=[1.0, 2.0, 3.0],
                go_cue_time=[0.5, 1.5, 2.5],
                condition=[0, 1, 2],
                timekeys=["go_cue_time"],
            ),
            units=ArrayDict(
                id=["unit01", "unit02", "unit03"],
                brain_region=["M1", "M1", "PMd"],
            ),
        )

    # --- basic deletion ---

    def test_delete_top_level(self, data):
        data.delete_nested_attribute("session_id")
        with pytest.raises(AttributeError):
            data.session_id  # noqa: B018

    def test_delete_nested_column_irregular_ts(self, data):
        data.delete_nested_attribute("spikes.waveforms")
        assert "waveforms" not in data.spikes.keys()
        with pytest.raises(AttributeError):
            data.spikes.waveforms  # noqa: B018
        assert "timestamps" in data.spikes.keys()
        assert "unit_index" in data.spikes.keys()

    def test_delete_nested_column_arraydict(self, data):
        data.delete_nested_attribute("units.brain_region")
        assert "brain_region" not in data.units.keys()
        with pytest.raises(AttributeError):
            data.units.brain_region  # noqa: B018
        assert "id" in data.units.keys()

    def test_delete_non_timekey_interval_column(self, data):
        data.delete_nested_attribute("trials.condition")
        assert "condition" not in data.trials.keys()
        with pytest.raises(AttributeError):
            data.trials.condition  # noqa: B018
        assert "start" in data.trials.keys()
        assert "end" in data.trials.keys()

    # --- timekey deregistration ---

    def test_delete_timekey_irregular_ts_deregisters(self, data):
        assert "offset_time" in data.spikes.timekeys()
        data.delete_nested_attribute("spikes.offset_time")
        assert "offset_time" not in data.spikes.keys()
        assert "offset_time" not in data.spikes.timekeys()

    def test_delete_timekey_irregular_ts_slice_still_works(self, data):
        data.delete_nested_attribute("spikes.offset_time")
        sliced = data.slice(1.0, 3.0)
        assert len(sliced.spikes) == 3

    def test_delete_timekey_interval_deregisters(self, data):
        assert "go_cue_time" in data.trials.timekeys()
        data.delete_nested_attribute("trials.go_cue_time")
        assert "go_cue_time" not in data.trials.keys()
        assert "go_cue_time" not in data.trials.timekeys()

    def test_delete_timekey_interval_slice_still_works(self, data):
        data.delete_nested_attribute("trials.go_cue_time")
        sliced = data.slice(0.0, 2.0)
        assert len(sliced.trials) == 2

    # --- protected attributes raise ---

    def test_raises_on_irregular_ts_timestamps(self, data):
        with pytest.raises(AttributeError, match="timestamps"):
            data.delete_nested_attribute("spikes.timestamps")

    def test_raises_on_interval_start(self, data):
        with pytest.raises(AttributeError, match="start"):
            data.delete_nested_attribute("trials.start")

    def test_raises_on_interval_end(self, data):
        with pytest.raises(AttributeError, match="end"):
            data.delete_nested_attribute("trials.end")

    # --- nonexistent paths raise ---

    def test_raises_on_nonexistent_intermediate(self, data):
        with pytest.raises(AttributeError):
            data.delete_nested_attribute("nonexistent.attr")

    def test_raises_on_nonexistent_leaf(self, data):
        with pytest.raises(AttributeError):
            data.delete_nested_attribute("spikes.nonexistent")

    # --- __delattr__ guard applies outside delete_nested_attribute too ---

    def test_direct_delattr_timestamps_raises(self, data):
        with pytest.raises(AttributeError):
            delattr(data.spikes, "timestamps")

    def test_direct_delattr_interval_start_raises(self, data):
        with pytest.raises(AttributeError):
            delattr(data.trials, "start")

    def test_direct_delattr_interval_end_raises(self, data):
        with pytest.raises(AttributeError):
            delattr(data.trials, "end")

    def test_direct_delattr_private_interval_raises(self, data):
        with pytest.raises(AttributeError):
            delattr(data.trials, "_timekeys")


@pytest.mark.parametrize("domain_kwargs", [{}, {"domain": "auto"}])
def test_data_auto_domain(domain_kwargs):
    data = Data(
        session_id="session_0",
        spikes=IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
            unit_index=[0, 0, 1, 0, 1, 2],
            waveforms=np.zeros((6, 48)),
            domain="auto",
        ),
        lfp=RegularTimeSeries(
            raw=np.zeros((1000, 3)),
            sampling_rate=250.0,
        ),
        units=ArrayDict(
            id=["unit01", "unit02", "unit03"],
            brain_region=["M1", "M1", "PMd"],
        ),
        trials=Interval(
            start=[0.0, 1.0, 5.0],
            end=[1.0, 2.0, 6.0],
            go_cue_time=[0.5, 1.5, 2.5],
            drifting_gratings_dir=[0, 45, 90],
        ),
        drifting_gratings_imgs=np.zeros((8, 3, 32, 32)),
        nested=Data(trials=Interval(start=[8.0], end=[9.0])),
        **domain_kwargs,
    )

    np.testing.assert_allclose(data.domain.start, np.array([0, 5, 8]))
    np.testing.assert_allclose(data.domain.end, np.array([4, 6, 9]))


@pytest.mark.parametrize("domain_kwargs", [{}, {"domain": "auto"}])
def test_data_auto_domain_without_time_based_attributes(domain_kwargs):
    data = Data(id="jenkins", nested=Data(age=5.0), **domain_kwargs)
    assert data.domain is None

    # the domain is only inferred at construction
    with pytest.raises(ValueError, match="must have a domain"):
        data.spikes = IrregularTimeSeries(timestamps=[0.0, 1.0, 2.0])


def test_data_auto_domain_with_empty_interval():
    # an empty Interval is still a time-based attribute, so the domain is not None
    data = Data(trials=Interval(start=[], end=[]))
    assert isinstance(data.domain, Interval)
    assert len(data.domain) == 0


def test_data_invalid_domain():
    trials = Interval(start=[0.0], end=[1.0])

    with pytest.raises(ValueError, match="must have a domain"):
        Data(trials=trials, domain=None)

    with pytest.raises(ValueError, match="domain must be an Interval"):
        Data(trials=trials, domain=5)  # ty: ignore[invalid-argument-type]


def test_data_save(tmp_path):
    data_to_save = Data(
        session_id="session_lazy_hsna_test",
        some_numpy_array=[10, 20, 30],
        spikes=IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
            unit_index=[0, 0, 1, 0, 1, 2],
            domain="auto",
        ),
        units=ArrayDict(
            id=["u0_hsna", "u1_hsna"],
            type=["typeA_hsna", "typeB_hsna"],
        ),
        domain=Interval(0.0, 3.0),
    )

    data_to_save.save(tmp_path / "data.h5")

    with Data.load(tmp_path / "data.h5") as saved_data:
        assert saved_data.session_id == data_to_save.session_id
        np.testing.assert_array_equal(
            saved_data.some_numpy_array, data_to_save.some_numpy_array
        )
        np.testing.assert_array_equal(
            saved_data.spikes.timestamps, data_to_save.spikes.timestamps
        )
        np.testing.assert_array_equal(
            saved_data.spikes.unit_index, data_to_save.spikes.unit_index
        )
        np.testing.assert_array_equal(
            saved_data.spikes.domain.start, data_to_save.spikes.domain.start
        )
        np.testing.assert_array_equal(
            saved_data.spikes.domain.end, data_to_save.spikes.domain.end
        )

        np.testing.assert_array_equal(saved_data.units.id, data_to_save.units.id)
        np.testing.assert_array_equal(saved_data.units.type, data_to_save.units.type)

        np.testing.assert_array_equal(
            saved_data.domain.start, data_to_save.domain.start
        )
        np.testing.assert_array_equal(saved_data.domain.end, data_to_save.domain.end)


def test_data_save_load_no_extension(tmp_path):
    data_to_save = Data(
        session_id="session_0",
        some_numpy_array=[10, 20, 30],
        domain=Interval(0.0, 3.0),
    )

    data_to_save.save(tmp_path / "data_no_extension")
    assert (tmp_path / "data_no_extension").exists() is False

    saved_data = Data.load(tmp_path / "data_no_extension.h5")
    saved_data.close()


def test_data_save_load_random_extension(tmp_path):
    data_to_save = Data(
        session_id="session_0",
        some_numpy_array=[10, 20, 30],
        domain=Interval(0.0, 3.0),
    )

    data_to_save.save(tmp_path / "data_random_extension.data")
    saved_data = Data.load(tmp_path / "data_random_extension.data")
    saved_data.close()


def test_attribute_error_in_getattribute_reports_inner_name():
    # regression test for #375: an AttributeError raised while getting an existing
    # attribute should surface as-is, not as "x not found"
    class Broken(Data):
        def __getattribute__(self, name):
            if name == "x":
                self._missing  # noqa: B018
            return super().__getattribute__(name)

    data = Broken(x=1)
    with pytest.raises(AttributeError, match="_missing") as exc_info:
        data.x  # noqa: B018
    # the error should point at the inner missing attribute, not `x`
    assert exc_info.value.name == "_missing"
