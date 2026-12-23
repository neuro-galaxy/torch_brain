import os
import tempfile

import h5py
import numpy as np
import pandas as pd
import pytest

from torch_brain.data import Interval, IrregularTimeSeries, LazyIrregularTimeSeries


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


def test_irregular_timeseries():
    data = IrregularTimeSeries(
        unit_index=np.array([0, 0, 1, 0, 1, 2]),
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        waveforms=np.zeros((6, 48)),
        timekeys=["timestamps"],
        domain="auto",
    )

    assert data.keys() == ["timestamps", "unit_index", "waveforms"]
    assert len(data) == 6

    np.testing.assert_allclose(data.domain.start, np.array([0.1]))
    np.testing.assert_allclose(data.domain.end, np.array([0.6]))

    assert data.is_sorted()

    # setting an incorrect attribute
    with pytest.raises(ValueError):
        data.wrong_len = np.array([0, 1, 2, 3])

    with pytest.raises(ValueError, match="cannot contain NaNs"):
        data = IrregularTimeSeries(
            timestamps=np.array([0.1, np.nan, 0.3, 0.4, 0.5, 0.6]),
            domain="auto",
        )


def test_irregular_timeseries_select_by_mask():
    # test masking
    data = IrregularTimeSeries(
        unit_index=np.array([0, 0, 1, 0, 1, 2]),
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        waveforms=np.zeros((6, 48)),
        timekeys=["timestamps"],
        domain="auto",
    )

    mask = data.unit_index == 0

    data = data.select_by_mask(mask)

    assert len(data) == 3
    np.testing.assert_array_equal(data.timestamps, np.array([0.1, 0.2, 0.4]))


def test_irregular_timeseries_slice():
    data = IrregularTimeSeries(
        unit_index=np.array([0, 0, 1, 0, 1, 2]),
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        waveforms=np.zeros((6, 48)),
        timekeys=["timestamps"],
        domain="auto",
    )

    data = data.slice(0.2, 0.5)

    assert len(data) == 3
    np.testing.assert_allclose(data.timestamps, np.array([0.0, 0.1, 0.2]))
    np.testing.assert_allclose(data.unit_index, np.array([0, 1, 0]))

    assert len(data.domain) == 1
    assert data.domain.start[0] == 0.0
    assert data.domain.end[0] == 0.3

    data = data.slice(0.05, 0.25)

    assert len(data) == 2
    np.testing.assert_allclose(data.timestamps, np.array([0.05, 0.15]))
    np.testing.assert_allclose(data.unit_index, np.array([1, 0]))

    assert len(data.domain) == 1
    assert data.domain.start[0] == 0.0
    assert data.domain.end[0] == 0.2

    data = IrregularTimeSeries(
        unit_index=np.array([0, 0, 1, 0, 1, 2]),
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        waveforms=np.zeros((6, 48)),
        timekeys=["timestamps"],
        domain="auto",
    )

    data = data.slice(0.2, 0.5, reset_origin=False)

    assert len(data) == 3
    np.testing.assert_allclose(data.timestamps, np.array([0.2, 0.3, 0.4]))
    np.testing.assert_allclose(data.unit_index, np.array([0, 1, 0]))

    assert len(data.domain) == 1
    assert data.domain.start[0] == 0.2
    assert data.domain.end[0] == 0.5

    data = data.slice(0.25, 0.45, reset_origin=False)

    assert len(data) == 2
    np.testing.assert_allclose(data.timestamps, np.array([0.3, 0.4]))
    np.testing.assert_allclose(data.unit_index, np.array([1, 0]))

    assert len(data.domain) == 1
    assert data.domain.start[0] == 0.25
    assert data.domain.end[0] == 0.45


@pytest.mark.parametrize(
    "second, expected",
    [
        ((2.0, 10.0), [5, 6, 7, 8, 9]),  # starts before first slice
        ((6.0, 15.0), [6, 7, 8, 9, 10, 11]),  # ends after first slice
        ((2.0, 15.0), [5, 6, 7, 8, 9, 10, 11]),  # contains first slice
        ((15.0, 20.0), []),  # after first slice
        ((0.0, 3.0), []),  # before first slice
    ],
)
def test_consecutive_slice_outside_previous_slice_no_reset_origin(second, expected):
    data = IrregularTimeSeries(timestamps=np.arange(20.0))
    data = data.slice(5.0, 12.0, reset_origin=False)
    data = data.slice(*second, reset_origin=False)
    np.testing.assert_array_equal(data.timestamps, expected)


def test_consecutive_slice_outside_previous_slice_with_reset_origin():
    data = IrregularTimeSeries(timestamps=np.arange(20.0))
    data = data.slice(5.0, 12.0)  # timestamps are now 0..6
    data = data.slice(-3.0, 10.0)  # starts before and ends after first slice
    np.testing.assert_array_equal(data.timestamps, [3, 4, 5, 6, 7, 8, 9])


def test_irregular_timeseries_unsorted_slice():
    sorter = np.array([0, 3, 1, 4, 2, 5])
    data = IrregularTimeSeries(
        unit_index=np.array([0, 1, 2, 3, 4, 5])[sorter],
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])[sorter],
        waveforms=np.zeros((6, 48)),
        timekeys=["timestamps"],
        domain="auto",
    )

    data = data.slice(0.2, 0.6, reset_origin=False)

    assert len(data) == 4
    np.testing.assert_allclose(data.timestamps, np.array([0.2, 0.3, 0.4, 0.5]))
    np.testing.assert_allclose(data.unit_index, np.array([1, 2, 3, 4]))

    assert len(data.domain) == 1
    assert data.domain.start[0] == 0.2
    assert data.domain.end[0] == 0.6


def test_irregular_timeseries_select_by_interval():
    data = IrregularTimeSeries(
        unit_index=np.array([0, 0, 1, 0, 1, 2]),
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        waveforms=np.zeros((6, 48)),
        timekeys=["timestamps"],
        domain="auto",
    )

    selection_interval = Interval(
        start=np.array([0.2, 0.5]),
        end=np.array([0.4, 0.6]),
    )
    data = data.select_by_interval(selection_interval)

    assert len(data) == 3
    np.testing.assert_allclose(data.timestamps, np.array([0.2, 0.3, 0.5]))
    np.testing.assert_allclose(data.unit_index, np.array([0, 1, 1]))

    assert len(data.domain) == 2
    np.testing.assert_allclose(data.domain.start, selection_interval.start)
    np.testing.assert_allclose(data.domain.end, selection_interval.end)


def test_irregular_timeseries_unsorted_select_by_interval():
    data = IrregularTimeSeries(
        unit_index=np.array([0, 1, 2, 3, 4, 5]),
        timestamps=np.array([0.1, 0.3, 0.2, 0.6, 0.5, 0.4]),
        waveforms=np.zeros((6, 48)),
        timekeys=["timestamps"],
        domain="auto",
    )

    selection_interval = Interval(
        start=np.array([0.2, 0.5]),
        end=np.array([0.4, 0.6]),
    )
    data = data.select_by_interval(selection_interval)

    assert len(data) == 3
    np.testing.assert_allclose(data.timestamps, np.array([0.3, 0.2, 0.5]))
    np.testing.assert_allclose(data.unit_index, np.array([1, 2, 4]))

    assert len(data.domain) == 2
    np.testing.assert_allclose(data.domain.start, selection_interval.start)
    np.testing.assert_allclose(data.domain.end, selection_interval.end)


def test_irregular_timeseries_lazy_select_by_interval(test_filepath):
    data = IrregularTimeSeries(
        unit_index=np.array([0, 0, 1, 0, 1, 2]),
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        values=np.array([0, 1, 2, 3, 4, 5]),
        waveforms=np.zeros((6, 48)),
        timekeys=["timestamps"],
        domain="auto",
    )

    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    del data

    with h5py.File(test_filepath, "r") as f:
        data = LazyIrregularTimeSeries.from_hdf5(f)

        selection_interval = Interval(
            start=np.array([0.2, 0.5]),
            end=np.array([0.4, 0.6]),
        )
        data = data.select_by_interval(selection_interval)

        assert len(data) == 3
        np.testing.assert_allclose(data.timestamps, np.array([0.2, 0.3, 0.5]))
        np.testing.assert_allclose(data.unit_index, np.array([0, 1, 1]))

        assert len(data.domain) == 2
        np.testing.assert_allclose(data.domain.start, selection_interval.start)
        np.testing.assert_allclose(data.domain.end, selection_interval.end)


def test_irregular_timeseries_sortedness():
    a = IrregularTimeSeries(np.array([0.0, 1.0, 2.0]), domain="auto")
    assert a.is_sorted()

    a.timestamps = np.array([0.0, 2.0, 1.0])
    assert not a.is_sorted()

    a = a.slice(0, 1.5)
    np.testing.assert_allclose(a.timestamps, np.array([0, 1]))


def test_lazy_irregular_timeseries(test_filepath):
    data = IrregularTimeSeries(
        unit_index=np.array([0, 0, 1, 0, 1, 2]),
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        values=np.array([0, 1, 2, 3, 4, 5]),
        waveforms=np.zeros((6, 48)),
        timekeys=["timestamps"],
        domain="auto",
    )

    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    del data

    with h5py.File(test_filepath, "r") as f:
        data = LazyIrregularTimeSeries.from_hdf5(f)

        assert len(data) == 6

        # make sure that nothing is loaded yet
        assert all(isinstance(data.__dict__[key], h5py.Dataset) for key in data.keys())

        # try loading one attribute
        unit_index = data.unit_index
        # make sure that the attribute is loaded
        assert isinstance(unit_index, np.ndarray)
        # make sure that the attribute is loaded correctly
        np.testing.assert_array_equal(unit_index, np.array([0, 0, 1, 0, 1, 2]))
        # make sure that the loaded attribute replaced the h5py.Dataset reference
        assert isinstance(data.__dict__["unit_index"], np.ndarray)
        assert all(
            isinstance(data.__dict__[key], h5py.Dataset)
            for key in data.keys()
            if key != "unit_index"
        )

        assert data.__class__ == LazyIrregularTimeSeries

        _ = data.timestamps
        assert data.__class__ == LazyIrregularTimeSeries

        _ = data.waveforms
        _ = data.values
        # final attribute was accessed, the object should automatically convert to ArrayDict
        assert data.__class__ == IrregularTimeSeries

    del data

    with h5py.File(test_filepath, "r") as f:
        data = LazyIrregularTimeSeries.from_hdf5(f)

        # try masking
        mask = data.unit_index != 1
        data = data.select_by_mask(mask)

        # make sure only brain_region was loaded
        assert isinstance(data.__dict__["unit_index"], np.ndarray)
        assert all(
            isinstance(data.__dict__[key], h5py.Dataset)
            for key in data.keys()
            if key != "unit_index"
        )

        np.testing.assert_array_equal(data.timestamps, np.array([0.1, 0.2, 0.4, 0.6]))
        assert len(data) == 4

        np.testing.assert_array_equal(data._lazy_ops.mask, mask)

        # load another attribute
        values = data.values
        assert isinstance(values, np.ndarray)
        np.testing.assert_array_equal(values, np.array([0, 1, 3, 5]))

        # mask again!
        mask = data.unit_index == 2

        # make a new object data2 (mask is not inplace)
        data2 = data.select_by_mask(mask)

        assert len(data2) == 1
        # make sure that the attribute was never accessed, is still not accessed
        assert isinstance(data2.__dict__["waveforms"], h5py.Dataset)

        # check if the mask was applied twice correctly!
        np.testing.assert_allclose(data2.waveforms, np.zeros((1, 48)))

        # make sure that data is still intact
        assert len(data) == 4
        np.testing.assert_array_equal(data.unit_index, np.array([0, 0, 0, 2]))

        # try rewriting an attribute
        data.unit_index = np.array([0, -1, 2])[data.unit_index]

    del data, data2

    with h5py.File(test_filepath, "r") as f:
        data = LazyIrregularTimeSeries.from_hdf5(f)

        data = data.slice(0.15, 0.6)
        np.testing.assert_allclose(data.timestamps, np.array([0.05, 0.15, 0.25, 0.35]))

        assert all(
            isinstance(data.__dict__[key], h5py.Dataset)
            for key in data.keys()
            if key != "timestamps"
        )

        np.testing.assert_allclose(data.values, np.array([1, 2, 3, 4]))

        data = data.slice(0.15, 0.3)

        np.testing.assert_allclose(data.timestamps, np.array([0.0, 0.1]))
        np.testing.assert_allclose(data.values, np.array([2, 3]))
        np.testing.assert_allclose(data.unit_index, np.array([1, 0]))

    del data

    # try slicing and masking

    with h5py.File(test_filepath, "r") as f:
        data = LazyIrregularTimeSeries.from_hdf5(f)

        data = data.slice(0.15, 0.6)
        mask = data.unit_index == 0
        data = data.select_by_mask(mask)

        np.testing.assert_allclose(data.timestamps, np.array([0.05, 0.25]))
        np.testing.assert_allclose(data.values, np.array([1, 3]))


@pytest.mark.parametrize("load_between", [False, True])
@pytest.mark.parametrize("reset_origin", [False, True])
@pytest.mark.parametrize(
    "first, second",
    [
        ((5.0, 12.0), (6.0, 10.0)),  # second slice nested in first
        ((5.0, 12.0), (2.0, 10.0)),  # second slice starts before first
        ((5.0, 12.0), (6.0, 15.0)),  # second slice ends after first
        ((5.0, 12.0), (2.0, 15.0)),  # second slice contains first
        ((5.0, 12.0), (15.0, 20.0)),  # second slice after first (disjoint)
        ((5.0, 12.0), (0.0, 3.0)),  # second slice before first (disjoint)
    ],
)
def test_lazy_irregular_timeseries_double_slice(
    test_filepath, reset_origin, first, second, load_between
):
    # Slicing a lazy irregular TS twice must match the same operation on eager
    # intervals.
    data = IrregularTimeSeries(
        timestamps=np.arange(20, dtype=np.float64),
        values=np.arange(20),
        unit_index=np.arange(20) % 3,
    )
    if reset_origin:
        # express the second window relative to the first slice's new origin
        second = (second[0] - first[0], second[1] - first[0])

    expected = data.slice(*first, reset_origin=reset_origin).slice(
        *second, reset_origin=reset_origin
    )

    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        lazy = LazyIrregularTimeSeries.from_hdf5(f)
        lazy = lazy.slice(*first, reset_origin=reset_origin)
        if load_between:
            # resolves timestamps; unit_index stays lazy so the object is still lazy
            _ = lazy.values
            assert isinstance(lazy, LazyIrregularTimeSeries)
        lazy = lazy.slice(*second, reset_origin=reset_origin)

        np.testing.assert_allclose(lazy.timestamps, expected.timestamps)
        np.testing.assert_array_equal(lazy.values, expected.values)
        np.testing.assert_array_equal(lazy.unit_index, expected.unit_index)
        np.testing.assert_allclose(lazy.domain.start, expected.domain.start)
        np.testing.assert_allclose(lazy.domain.end, expected.domain.end)


def test_irregular_select_by_mask_preserves_private_attrs():
    data = IrregularTimeSeries(
        unit_index=np.array([0, 0, 1, 0, 1, 2]),
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        go_cue_time=np.array([0.15, 0.25, 0.35, 0.45, 0.55, 0.65]),
        timekeys=["timestamps", "go_cue_time"],
        domain=Interval(0, 1),
    )
    assert data.is_sorted()

    result = data.select_by_mask(data.unit_index != 1)

    assert result.timekeys() == ["timestamps", "go_cue_time"]
    assert result._sorted is True
    np.testing.assert_array_equal(result.domain.start, data.domain.start)
    np.testing.assert_array_equal(result.domain.end, data.domain.end)


def test_lazy_irregular_select_by_mask_preserves_private_attrs(test_filepath):
    # `select_by_mask` on a Lazy object must auto-propagate private attrs set
    # by from_hdf5 (e.g. `_sorted`), not just the hand-listed ones.
    data = IrregularTimeSeries(
        unit_index=np.array([0, 0, 1, 0, 1, 2]),
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        go_cue_time=np.array([0.15, 0.25, 0.35, 0.45, 0.55, 0.65]),
        timekeys=["timestamps", "go_cue_time"],
        domain=Interval(0, 1),
    )

    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        data = LazyIrregularTimeSeries.from_hdf5(f)
        assert data._sorted is True

        mask = data.unit_index != 1
        result = data.select_by_mask(mask)

        assert result._sorted is True
        assert result.timekeys() == ["timestamps", "go_cue_time"]
        np.testing.assert_array_equal(result.domain.start, data.domain.start)
        np.testing.assert_array_equal(result.domain.end, data.domain.end)


def test_lazy_irregular_select_by_mask_after_unresolved_slice(test_filepath):
    # With only timestamps, `len()` inside `select_by_mask` resolves the pending
    # slice and loads every attribute, which turns the object into an
    # `IrregularTimeSeries`.
    data = IrregularTimeSeries(
        timestamps=np.arange(10, dtype=np.float64),
        domain="auto",
    )
    expected = data.slice(2.5, 7.5)
    mask = np.arange(len(expected)) % 2 == 0
    expected = expected.select_by_mask(mask)

    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        lazy = LazyIrregularTimeSeries.from_hdf5(f).slice(2.5, 7.5)
        result = lazy.select_by_mask(mask)

        assert type(result) is IrregularTimeSeries
        np.testing.assert_allclose(result.timestamps, expected.timestamps)
        np.testing.assert_allclose(result.domain.start, expected.domain.start)
        np.testing.assert_allclose(result.domain.end, expected.domain.end)


def test_lazy_irregular_timeseries_disjoint_double_slice(test_filepath):
    # Two lazy slices that don't overlap leave a window with start > end.
    # If there are timestamps between end and start, resolved indices would
    # have end_idx < start_idx, which should become an empty selection.
    data = IrregularTimeSeries(
        timestamps=np.array([1.0, 5.2, 5.5, 5.8, 9.0]),
        values=np.arange(5),
        unit_index=np.arange(5) % 3,
        domain=Interval(0.0, 10.0),
    )
    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        lazy = LazyIrregularTimeSeries.from_hdf5(f)
        lazy = lazy.slice(5.6, 10.0, reset_origin=False)
        lazy = lazy.slice(0.0, 5.4, reset_origin=False)

        assert len(lazy) == 0
        start_idx, end_idx = lazy._lazy_ops.start_end_idx
        assert start_idx == end_idx
        assert lazy.values.shape == (0,)
        assert lazy.unit_index.shape == (0,)


def test_lazy_irregular_timeseries_slice_start_after_end(test_filepath):
    # With timestamps loaded, slicing with start > end should give an empty
    # selection (like the non-lazy slice), not a negative size.
    data = IrregularTimeSeries(
        timestamps=np.array([1.0, 2.0, 3.0, 4.0]),
        values=np.arange(4),
        domain=Interval(0.0, 5.0),
    )
    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        lazy = LazyIrregularTimeSeries.from_hdf5(f)
        # Force slice to go through the resolved pathway.
        lazy.timestamps  # noqa: B018
        lazy = lazy.slice(3.5, 1.5)

        assert len(lazy) == 0
        assert lazy.values.shape == (0,)


def test_irregular_set_domain():
    data = IrregularTimeSeries(
        unit_index=np.array([0, 0, 1, 0, 1, 2]),
        timestamps=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        values=np.array([0, 1, 2, 3, 4, 5]),
        waveforms=np.zeros((6, 48)),
        timekeys=["timestamps"],
        domain="auto",
    )

    # auto domain should span the full timestamp range
    np.testing.assert_allclose(data.domain.start, np.array([0.1]))
    np.testing.assert_allclose(data.domain.end, np.array([0.6]))

    # setting with a non-Interval should raise
    with pytest.raises(ValueError):
        data.domain = np.array([0.2, 0.4])

    # setting with an overlapping domain should raise
    with pytest.raises(ValueError):
        data.domain = Interval(start=np.array([0.1, 0.3]), end=np.array([0.4, 0.5]))

    # setting with an unsorted domain should auto-sort
    data.domain = Interval(start=np.array([0.5, 0.1]), end=np.array([0.6, 0.2]))
    np.testing.assert_allclose(data.domain.start, np.array([0.1, 0.5]))
    np.testing.assert_allclose(data.domain.end, np.array([0.2, 0.6]))

    # setting with a valid Interval should work
    data.domain = Interval(start=0.2, end=0.4)
    np.testing.assert_allclose(data.domain.start, np.array([0.2]))
    np.testing.assert_allclose(data.domain.end, np.array([0.4]))


class TestIrregularTimeSeriesCoercion:
    def test_list(self):
        data = IrregularTimeSeries(
            timestamps=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            unit_index=[0, 0, 1, 0, 1, 2],
            domain="auto",
        )
        assert isinstance(data.timestamps, np.ndarray)
        assert isinstance(data.unit_index, np.ndarray)
        assert len(data) == 6
        np.testing.assert_allclose(data.domain.start, np.array([0.1]))
        np.testing.assert_allclose(data.domain.end, np.array([0.6]))

    def test_tuple(self):
        data = IrregularTimeSeries(
            timestamps=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
            unit_index=(0, 0, 1, 0, 1, 2),
            domain="auto",
        )
        assert isinstance(data.timestamps, np.ndarray)
        assert isinstance(data.unit_index, np.ndarray)
        assert len(data) == 6

    def test_pandas_series(self):
        data = IrregularTimeSeries(
            timestamps=pd.Series([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
            unit_index=pd.Series([0, 0, 1, 0, 1, 2]),
            domain="auto",
        )
        assert isinstance(data.timestamps, np.ndarray)
        assert isinstance(data.unit_index, np.ndarray)
        assert len(data) == 6
        np.testing.assert_allclose(data.domain.start, np.array([0.1]))
        np.testing.assert_allclose(data.domain.end, np.array([0.6]))


@pytest.mark.parametrize(
    "start, end, num_outside",
    [
        ([0.0], [4.0], 0),
        ([1.0], [3.0], 0),  # bounds are inclusive
        ([1.0 + 1e-9], [3.0 - 1e-9], 0),  # within tolerance
        ([0.0, 2.0], [2.0, 4.0], 0),  # touching intervals
        ([1.5], [4.0], 1),  # before
        ([0.0], [1.5], 2),  # after
        ([0.0, 2.5], [1.5, 4.0], 1),  # in a gap
        ([], [], 3),
    ],
)
@pytest.mark.parametrize("timestamps", [[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]])
def test_validate_timestamps_in_domain(timestamps, start, end, num_outside):
    domain = Interval(np.array(start, dtype=float), np.array(end, dtype=float))
    data = IrregularTimeSeries(timestamps=timestamps, domain=domain)

    if num_outside == 0:
        data.validate()
    else:
        with pytest.raises(ValueError, match=f"{num_outside} out of 3 timestamps"):
            data.validate()


def test_validate_requires_timestamps_timekey():
    data = IrregularTimeSeries(np.array([0.0, 1.0]))
    data._timekeys.remove("timestamps")
    with pytest.raises(ValueError, match="'timestamps' must be a time attribute"):
        data.validate()


@pytest.mark.parametrize("key", ["timestamps", "cue"])
@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_validate_timekeys_float64(key, dtype):
    data = IrregularTimeSeries(
        np.array([0.0, 1.0]), cue=np.array([0.5, 1.5]), timekeys=["cue"]
    )
    data.validate()
    # bypass checks or conversion for timekey attribute
    data.__dict__[key] = data.__dict__[key].astype(dtype)
    with pytest.raises(ValueError, match=f"{key} must be float64"):
        data.validate()


@pytest.mark.parametrize("op", [None, "mask", "slice", "mask_and_slice"])
@pytest.mark.parametrize(
    "corruption, match",
    [
        (None, None),
        ("zeros", "does not match the timestamps"),
        ("start", "does not match the timestamps"),
        ("too_short", "does not cover all timestamps"),
    ],
)
def test_validate_timestamp_indices_1s_values(test_filepath, corruption, match, op):
    data = IrregularTimeSeries(
        timestamps=0.1 + np.arange(20) / 2, domain=Interval(0.1, 10.1)
    )
    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        lazy_data = LazyIrregularTimeSeries.from_hdf5(f)
        if corruption == "zeros":
            lazy_data._timestamp_indices_1s[:] = 0
        elif corruption == "start":
            lazy_data._timestamp_indices_1s_t0 += 3.0
        elif corruption == "too_short":
            lazy_data._timestamp_indices_1s = lazy_data._timestamp_indices_1s[:3]

        # the index is fully checked, even if only part of the timestamps are selected
        if op in ("mask", "mask_and_slice"):
            lazy_data = lazy_data.select_by_mask(np.arange(20) % 2 == 0)
        if op in ("slice", "mask_and_slice"):
            lazy_data = lazy_data.slice(1.0, 2.0)

        if corruption is None:
            lazy_data.validate()
        else:
            with pytest.raises(ValueError, match=match):
                lazy_data.validate()
