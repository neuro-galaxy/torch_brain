import h5py
import numpy as np
import pandas as pd
import pytest

from torch_brain.data import Interval, LazyInterval


@pytest.fixture
def test_filepath(request):
    import os
    import tempfile

    tmpfile = tempfile.NamedTemporaryFile(suffix=".h5", delete=False)
    filepath = tmpfile.name

    def finalizer():
        tmpfile.close()
        # clean up the temporary file after the test
        if os.path.exists(filepath):
            os.remove(filepath)

    request.addfinalizer(finalizer)
    return filepath


def test_interval():
    data = Interval(
        start=np.array([0.0, 1, 2]),
        end=np.array([1, 2, 3]),
        go_cue_time=np.array([0.5, 1.5, 2.5]),
        drifting_gratings_dir=np.array([0, 45, 90]),
        timekeys=["start", "end", "go_cue_time"],
    )

    assert data.keys() == ["start", "end", "go_cue_time", "drifting_gratings_dir"]
    assert len(data) == 3

    assert data.is_sorted()
    assert data.is_disjoint()

    # setting an incorrect attribute
    with pytest.raises(ValueError):
        data.wrong_len = np.array([0, 1, 2, 3])

    with pytest.raises(AssertionError):
        data = Interval(
            start=np.array([0.1, np.nan, 0.3, 0.4, 0.5, 0.6]),
            end=np.array([1, 2, 3, 4, 5, 6]),
        )


def test_interval_select_by_mask():
    # test masking
    data = Interval(
        start=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8]),
        end=np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]),
        go_cue_time=np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]),
        drifting_gratings_dir=np.array([0, 45, 90, 45, 180, 90, 0, 90, 45]),
        timekeys=["start", "end", "go_cue_time"],
    )

    mask = data.drifting_gratings_dir == 90

    data = data.select_by_mask(mask)

    assert len(data) == 3
    np.testing.assert_array_equal(data.start, np.array([2, 5, 7]))
    np.testing.assert_array_equal(data.end, np.array([3, 6, 8]))


def test_interval_slice():
    data = Interval(
        start=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8]),
        end=np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]),
        go_cue_time=np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]),
        drifting_gratings_dir=np.array([0, 45, 90, 45, 180, 90, 0, 90, 45]),
        timekeys=["start", "end", "go_cue_time"],
    )

    data = data.slice(2.0, 6.0)

    assert len(data) == 4
    np.testing.assert_allclose(data.start, np.array([0, 1, 2, 3]))
    np.testing.assert_allclose(data.end, np.array([1, 2, 3, 4]))
    np.testing.assert_allclose(data.go_cue_time, np.array([0.5, 1.5, 2.5, 3.5]))
    np.testing.assert_allclose(data.drifting_gratings_dir, np.array([90, 45, 180, 90]))

    data = data.slice(0.0, 2.0)

    assert len(data) == 2
    np.testing.assert_allclose(data.start, np.array([0, 1]))
    np.testing.assert_allclose(data.end, np.array([1, 2]))
    np.testing.assert_allclose(data.go_cue_time, np.array([0.5, 1.5]))
    np.testing.assert_allclose(data.drifting_gratings_dir, np.array([90, 45]))

    data = Interval(
        start=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8]),
        end=np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]),
        go_cue_time=np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]),
        drifting_gratings_dir=np.array([0, 45, 90, 45, 180, 90, 0, 90, 45]),
        timekeys=["start", "end", "go_cue_time"],
    )

    data = data.slice(2.0, 6.0, reset_origin=False)

    assert len(data) == 4
    np.testing.assert_allclose(data.start, np.array([2, 3, 4, 5]))
    np.testing.assert_allclose(data.end, np.array([3, 4, 5, 6]))
    np.testing.assert_allclose(data.go_cue_time, np.array([2.5, 3.5, 4.5, 5.5]))
    np.testing.assert_allclose(data.drifting_gratings_dir, np.array([90, 45, 180, 90]))

    data = data.slice(2.0, 4.0, reset_origin=True)

    assert len(data) == 2
    np.testing.assert_allclose(data.start, np.array([0, 1]))
    np.testing.assert_allclose(data.end, np.array([1, 2]))
    np.testing.assert_allclose(data.go_cue_time, np.array([0.5, 1.5]))
    np.testing.assert_allclose(data.drifting_gratings_dir, np.array([90, 45]))


@pytest.mark.parametrize(
    "second, expected_start, expected_end",
    [
        ((2.0, 10.0), [6.0], [7.0]),  # starts before first slice
        ((6.0, 15.0), [6.0, 11.8], [7.0, 12.3]),  # ends after first slice
        ((2.0, 15.0), [6.0, 11.8], [7.0, 12.3]),  # contains first slice
        ((15.0, 20.0), [], []),  # after first slice
        ((0.0, 3.0), [], []),  # before first slice
    ],
)
def test_consecutive_slice_outside_previous_slice_no_reset_origin(
    second, expected_start, expected_end
):
    data = Interval(
        start=[3.0, 6.0, 11.8, 13.0],
        end=[4.0, 7.0, 12.3, 14.0],
    )
    data = data.slice(5.0, 12.0, reset_origin=False)
    data = data.slice(*second, reset_origin=False)
    np.testing.assert_allclose(data.start, expected_start)
    np.testing.assert_allclose(data.end, expected_end)


def test_consecutive_slice_outside_previous_slice_with_reset_origin():
    data = Interval(
        start=[3.0, 6.0, 11.8, 13.0],
        end=[4.0, 7.0, 12.3, 14.0],
    )
    data = data.slice(5.0, 12.0)  # starts are now [1.0, 6.8]
    data = data.slice(-3.0, 10.0)  # starts before and ends after first slice
    np.testing.assert_allclose(data.start, [4.0, 9.8])
    np.testing.assert_allclose(data.end, [5.0, 10.3])


def test_lazy_interval(test_filepath):
    data = Interval(
        start=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8]),
        end=np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]),
        go_cue_time=np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]),
        drifting_gratings_dir=np.array([0, 45, 90, 45, 180, 90, 0, 90, 45]),
        timekeys=["start", "end", "go_cue_time"],
    )

    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    del data

    with h5py.File(test_filepath, "r") as f:
        data = LazyInterval.from_hdf5(f)

        assert len(data) == 9

        # make sure that nothing is loaded yet
        assert all(isinstance(data.__dict__[key], h5py.Dataset) for key in data.keys())

        # try loading one attribute
        start = data.start
        # make sure that the attribute is loaded
        assert isinstance(start, np.ndarray)
        # make sure that the attribute is loaded correctly
        np.testing.assert_array_equal(start, np.array([0, 1, 2, 3, 4, 5, 6, 7, 8]))
        # make sure that the loaded attribute replaced the h5py.Dataset reference
        assert isinstance(data.__dict__["start"], np.ndarray)
        assert all(
            isinstance(data.__dict__[key], h5py.Dataset)
            for key in data.keys()
            if key != "start"
        )

        assert data.__class__ == LazyInterval

        _ = data.end
        assert data.__class__ == LazyInterval

        _ = data.go_cue_time
        _ = data.drifting_gratings_dir
        # final attribute was accessed, the object should automatically convert to ArrayDict
        assert data.__class__ == Interval

    del data

    with h5py.File(test_filepath, "r") as f:
        data = LazyInterval.from_hdf5(f)

        # try masking
        mask = data.drifting_gratings_dir == 90
        data = data.select_by_mask(mask)

        # make sure only brain_region was loaded
        assert isinstance(data.__dict__["drifting_gratings_dir"], np.ndarray)
        assert all(
            isinstance(data.__dict__[key], h5py.Dataset)
            for key in data.keys()
            if key != "drifting_gratings_dir"
        )

        assert len(data) == 3
        np.testing.assert_array_equal(data.start, np.array([2, 5, 7]))

        np.testing.assert_array_equal(data._lazy_ops.mask, mask)

        # load another attribute
        go_cue_time = data.go_cue_time
        assert isinstance(go_cue_time, np.ndarray)
        np.testing.assert_array_equal(go_cue_time, np.array([2.5, 5.5, 7.5]))

        # mask again!
        mask = data.start >= 6

        # make a new object data2 (mask is not inplace)
        data2 = data.select_by_mask(mask)

        assert len(data2) == 1
        # make sure that the attribute was never accessed, is still not accessed
        assert isinstance(data2.__dict__["end"], h5py.Dataset)

        # check if the mask was applied twice correctly!
        np.testing.assert_allclose(data2.end, np.array([8]))

        # make sure that data is still intact
        assert len(data) == 3
        np.testing.assert_array_equal(data.end, np.array([3, 6, 8]))

    del data, data2

    with h5py.File(test_filepath, "r") as f:
        data = LazyInterval.from_hdf5(f)

        data = data.slice(2.0, 6.0)

        assert len(data) == 4
        np.testing.assert_allclose(data.start, np.array([0, 1, 2, 3]))
        np.testing.assert_allclose(data.end, np.array([1, 2, 3, 4]))

        assert all(
            isinstance(data.__dict__[key], h5py.Dataset)
            for key in data.keys()
            if key not in ["start", "end"]
        )

        np.testing.assert_allclose(data.go_cue_time, np.array([0.5, 1.5, 2.5, 3.5]))

        data = data.slice(0.0, 2.0)

        assert len(data) == 2
        np.testing.assert_allclose(data.start, np.array([0, 1]))
        np.testing.assert_allclose(data.end, np.array([1, 2]))
        np.testing.assert_allclose(data.go_cue_time, np.array([0.5, 1.5]))
        np.testing.assert_allclose(data.drifting_gratings_dir, np.array([90, 45]))

    del data

    # try slicing and masking

    with h5py.File(test_filepath, "r") as f:
        data = LazyInterval.from_hdf5(f)

        data = data.slice(2.0, 6.0)
        mask = data.drifting_gratings_dir == 90
        data = data.select_by_mask(mask)

        np.testing.assert_allclose(data.start, np.array([0, 3]))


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
def test_lazy_interval_double_slice(
    test_filepath, reset_origin, first, second, load_between
):
    # Slicing a lazy interval twice must match the same operation on eager intervals.
    data = Interval(
        start=np.arange(20, dtype=np.float64) - 0.3,
        end=np.arange(20, dtype=np.float64) + 0.3,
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
        lazy = LazyInterval.from_hdf5(f)
        lazy = lazy.slice(*first, reset_origin=reset_origin)
        if load_between:
            # resolves start/end; unit_index stays lazy so the object is still lazy
            _ = lazy.values
            assert isinstance(lazy, LazyInterval)
        lazy = lazy.slice(*second, reset_origin=reset_origin)

        np.testing.assert_allclose(lazy.start, expected.start)
        np.testing.assert_allclose(lazy.end, expected.end)
        np.testing.assert_array_equal(lazy.values, expected.values)
        np.testing.assert_array_equal(lazy.unit_index, expected.unit_index)


@pytest.mark.parametrize("reset_origin", [False, True])
class TestLazyIntervalLoadMaskSliceChain:
    r"""A chain of load/mask/slice steps on a :obj:`LazyInterval` must match the same
    mask/slice steps on an eager :obj:`Interval`.

    Steps:

    - ``"mask"``: drop every third interval.
    - ``"slice"``: slice to the next window in ``WINDOWS``.
    - ``"slice_empty"``: slice to a window with no intervals.
    - ``"load_<key>"``: load ``<key>`` of the lazy object only.
    """

    # Test will iterate over these windows when slices are chained
    WINDOWS = [(4.5, 15.5), (6.5, 13.5), (8.5, 11.5)]
    EMPTY_WINDOW = (100.5, 110.5)

    def _check_chain(self, test_filepath, steps, reset_origin):
        """Run an operation chain and compare eager-vs-lazy results."""
        data = Interval(
            start=np.arange(20, dtype=np.float64) - 0.3,
            end=np.arange(20, dtype=np.float64) + 0.3,
            values=np.arange(20),
            unit_index=np.arange(20) % 3,
        )
        with h5py.File(test_filepath, "w") as f:
            data.to_hdf5(f)

        with h5py.File(test_filepath, "r") as f:
            lazy = LazyInterval.from_hdf5(f)
            windows = iter(self.WINDOWS)
            origin = 0.0  # file time of the current origin
            for step in steps:
                if step == "mask":
                    mask = np.arange(len(data)) % 3 != 1
                    data, lazy = data.select_by_mask(mask), lazy.select_by_mask(mask)
                elif step in ("slice", "slice_empty"):
                    start, end = next(windows) if step == "slice" else self.EMPTY_WINDOW
                    start, end = start - origin, end - origin  # to current time
                    data = data.slice(start, end, reset_origin=reset_origin)
                    lazy = lazy.slice(start, end, reset_origin=reset_origin)
                    if reset_origin:
                        origin += start
                else:
                    getattr(lazy, step.removeprefix("load_"))

            assert len(lazy) == len(data)
            np.testing.assert_allclose(lazy.start, data.start)
            np.testing.assert_allclose(lazy.end, data.end)
            np.testing.assert_array_equal(lazy.values, data.values)
            np.testing.assert_array_equal(lazy.unit_index, data.unit_index)
            assert type(lazy) is Interval

    @pytest.mark.parametrize(
        "steps",
        [
            ["mask", "slice"],
            ["slice", "mask", "slice"],
            ["mask", "slice", "mask", "slice"],
        ],
        ids="+".join,
    )
    def test_mask_and_slice(self, test_filepath, steps, reset_origin):
        self._check_chain(test_filepath, steps, reset_origin)

    @pytest.mark.parametrize(
        "steps",
        [
            ["load_start", "slice"],
            ["load_end", "slice"],
            ["load_values", "slice"],
            ["mask", "load_start", "slice"],
            ["mask", "load_end", "slice"],
            ["mask", "load_values", "slice"],
            ["slice", "load_values", "mask", "slice"],
        ],
        ids="+".join,
    )
    def test_load_mask_and_slice(self, test_filepath, steps, reset_origin):
        self._check_chain(test_filepath, steps, reset_origin)

    def test_slice_loads_last_attribute(self, test_filepath, reset_origin):
        # Test a potentially tricky case:
        # slicing loads `end`, which can turn the object into an `Interval` mid-slice
        steps = ["load_values", "load_unit_index", "load_start", "slice"]
        self._check_chain(test_filepath, steps, reset_origin)

    @pytest.mark.parametrize(
        "steps", [["slice_empty"], ["mask", "slice_empty"]], ids="+".join
    )
    def test_empty_slice(self, test_filepath, steps, reset_origin):
        self._check_chain(test_filepath, steps, reset_origin)


def test_interval_select_by_mask_preserves_private_attrs():
    data = Interval(
        start=np.array([0.0, 1.0, 2.0]),
        end=np.array([1.0, 2.0, 3.0]),
        go_cue_time=np.array([0.5, 1.5, 2.5]),
        timekeys=["start", "end", "go_cue_time"],
    )
    assert data.is_sorted()

    result = data.select_by_mask(np.array([True, False, True]))

    assert result.timekeys() == ["start", "end", "go_cue_time"]
    assert result._sorted is True


def test_lazy_interval_select_by_mask_preserves_private_attrs(test_filepath):
    # `select_by_mask` on a Lazy object must auto-propagate private attrs set
    # by from_hdf5 (e.g. `_sorted`), not just the hand-listed ones.
    data = Interval(
        start=np.array([0.0, 1.0, 2.0]),
        end=np.array([1.0, 2.0, 3.0]),
        go_cue_time=np.array([0.5, 1.5, 2.5]),
        timekeys=["start", "end", "go_cue_time"],
    )

    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        data = LazyInterval.from_hdf5(f)
        assert data._sorted is True

        mask = np.array([True, False, True])
        result = data.select_by_mask(mask)

        assert result._sorted is True
        assert result.timekeys() == ["start", "end", "go_cue_time"]


def test_lazy_interval_select_by_mask_after_unresolved_slice(test_filepath):
    # With only start/end, `len()` inside `select_by_mask` resolves the pending
    # slice and loads every attribute, which turns the object into an `Interval`.
    data = Interval(
        start=np.arange(10, dtype=np.float64),
        end=np.arange(10, dtype=np.float64) + 0.5,
    )
    expected = data.slice(2.5, 7.5)
    mask = np.arange(len(expected)) % 2 == 0
    expected = expected.select_by_mask(mask)

    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        lazy = LazyInterval.from_hdf5(f).slice(2.5, 7.5)
        result = lazy.select_by_mask(mask)

        assert type(result) is Interval
        np.testing.assert_allclose(result.start, expected.start)
        np.testing.assert_allclose(result.end, expected.end)


def test_lazy_interval_slice_start_after_end(test_filepath):
    # With start/end loaded, slicing with start > end should give an empty
    # selection (like the non-lazy slice), not a negative size.
    data = Interval(
        start=np.array([0.0, 2.0, 4.0]),
        end=np.array([1.0, 3.0, 5.0]),
        values=np.arange(3),
    )
    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        lazy = LazyInterval.from_hdf5(f)
        # Force slice to go through the resolved pathway.
        lazy.start  # noqa: B018
        lazy = lazy.slice(3.5, 1.5)

        assert len(lazy) == 0
        assert lazy.values.shape == (0,)


def test_lazy_interval_slice_returns_interval_when_fully_loaded(test_filepath):
    # For an interval with just start/end, if start is read before a lazy slice,
    # slicing loads `end`, so the result must be an Interval (not LazyInterval).
    data = Interval(start=np.arange(10.0), end=np.arange(10.0) + 0.5)
    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        lazy = LazyInterval.from_hdf5(f)
        lazy.start  # noqa: B018
        out = lazy.slice(2.5, 7.5)
        assert type(out) is Interval


def test_interval_select_by_interval():
    data = Interval(
        start=np.array([0.0, 1, 2]),
        end=np.array([1, 2, 3]),
        go_cue_time=np.array([0.5, 1.5, 2.5]),
        drifting_gratings_dir=np.array([0, 45, 90]),
        timekeys=["start", "end", "go_cue_time"],
    )

    selection_interval = Interval(
        start=np.array([0.2, 2.5]),
        end=np.array([0.4, 3.12]),
    )
    data = data.select_by_interval(selection_interval)

    assert len(data) == 2
    np.testing.assert_allclose(data.start, np.array([0.0, 2.0]))
    np.testing.assert_allclose(data.end, np.array([1.0, 3.0]))
    np.testing.assert_allclose(data.go_cue_time, np.array([0.5, 2.5]))
    np.testing.assert_allclose(data.drifting_gratings_dir, np.array([0, 90]))


def test_interval_iter():
    data = Interval(
        start=np.array([0.0, 1, 2]),
        end=np.array([1, 2, 3]),
        some_other_attribute=np.array([0, 1, 2]),
    )

    assert list(data) == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]

    # test a single interval
    data = Interval(0.0, 1.0)
    assert list(data) == [(0.0, 1.0)]

    # test an empty interval
    data = Interval(np.array([]), np.array([]))
    assert list(data) == []


def test_linspace():
    result = Interval.linspace(0, 1, 10)
    expected = Interval(np.arange(0, 1.0, 0.1), np.arange(0.1, 1.1, 0.1))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)


def test_arange():
    result = Interval.arange(0.0, 1.0, 0.1)
    expected = Interval(np.arange(0, 1.0, 0.1), np.arange(0.1, 1.1, 0.1))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    result = Interval.arange(0.0, 1.0, 0.3)
    expected = Interval(np.array([0.0, 0.3, 0.6, 0.9]), np.array([0.3, 0.6, 0.9, 1.0]))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    result = Interval.arange(0.0, 1.0, 0.3, include_end=False)
    expected = Interval(np.array([0.0, 0.3, 0.6]), np.array([0.3, 0.6, 0.9]))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)


def test_split():
    interval = Interval.linspace(0, 1, 10)

    # split into 3 sets using an int list
    result = interval.split([6, 2, 2])
    expected = [
        Interval.linspace(0, 0.6, 6),
        Interval.linspace(0.6, 0.8, 2),
        Interval.linspace(0.8, 1, 2),
    ]
    assert len(result) == len(expected)
    for i in range(len(result)):
        np.testing.assert_allclose(result[i].start, expected[i].start)
        np.testing.assert_allclose(result[i].end, expected[i].end)

    # split into 2 sets using a float list
    result = interval.split([0.8, 0.2])
    expected = [Interval.linspace(0, 0.8, 8), Interval.linspace(0.8, 1, 2)]
    assert len(result) == len(expected)
    for i in range(len(result)):
        np.testing.assert_allclose(result[i].start, expected[i].start)
        np.testing.assert_allclose(result[i].end, expected[i].end)

    # shuffle
    result = interval.split([0.5, 0.5], shuffle=True, random_seed=42)
    print(result[0].start, result[1].start)
    print(result[0].end, result[1].end)
    expected = [
        Interval(
            start=np.array([0.0, 0.3, 0.5, 0.6, 0.7]),
            end=np.array([0.1, 0.4, 0.6, 0.7, 0.8]),
        ),
        Interval(
            start=np.array([0.1, 0.2, 0.4, 0.8, 0.9]),
            end=np.array([0.2, 0.3, 0.5, 0.9, 1.0]),
        ),
    ]
    assert len(result) == len(expected)
    for i in range(len(result)):
        np.testing.assert_allclose(result[i].start, expected[i].start)
        np.testing.assert_allclose(result[i].end, expected[i].end)


def test_and():
    def op(x, y):
        return x & y

    I1 = Interval.from_list([(1.0, 2.3)])
    I2 = Interval.from_list([(1.7, 6.9)])
    Iexp = Interval.from_list([(1.7, 2.3)])
    easy_symmetric_check(I1, I2, Iexp, op)

    I1 = Interval.from_list(
        [
            (1.0, 2.3),
            (3.0, 4.0),
            (5.6, 6.9),
            (8.0, 10.0),
        ]
    )
    I2 = Interval.from_list(
        [
            (1.7, 2.1),
            (3.2, 4.2),
            (5.4, 6.7),
            (8.2, 9.0),
            (9.5, 10.2),
        ]
    )
    Iexp = Interval.from_list(
        [
            (1.7, 2.1),
            (3.2, 4.0),
            (5.6, 6.7),
            (8.2, 9.0),
            (9.5, 10.0),
        ]
    )
    easy_symmetric_check(I1, I2, Iexp, op)

    I1 = Interval.from_list([(0.0, 1.0), (1.7, 6.9)])
    I2 = Interval.from_list([(0.0, 1.0), (6.9, 8.4)])
    Iexp = Interval.from_list(
        [
            (0.0, 1.0),
        ]
    )
    easy_symmetric_check(I1, I2, Iexp, op)

    I1 = Interval.from_list([(0.0, 1.0), (2.0, 3.0), (4.0, 5.0), (6.0, 7.0)])
    I2 = Interval.from_list([(10.0, 11.0), (12.0, 13.0), (14.0, 15.0), (16.0, 17.0)])

    Iexp = Interval(np.array([]), np.array([]))
    easy_symmetric_check(I1, I2, Iexp, op)

    I1 = Interval.from_list([(0.0, 1.0), (2.0, 3.0), (10.0, 11.0), (12.0, 13.0)])
    I2 = Interval.from_list([(1.0, 2.0), (3.0, 4.0), (11.0, 12.0), (13.0, 14.0)])
    Iexp = Interval(start=np.array([]), end=np.array([]))
    easy_symmetric_check(I1, I2, Iexp, op)


def test_or():
    def op(x, y):
        return x | y

    I1 = Interval.from_list([(1.0, 2.3)])
    I2 = Interval.from_list([(1.7, 6.9)])
    Iexp = Interval.from_list([(1.0, 6.9)])
    easy_symmetric_check(I1, I2, Iexp, op)

    I1 = Interval.from_list(
        [
            (1.0, 2.3),
            (3.0, 4.0),
            (5.6, 6.9),
            (8.0, 10.0),
        ]
    )
    I2 = Interval.from_list(
        [
            (1.7, 2.1),
            (3.2, 4.2),
            (5.4, 6.7),
            (8.2, 9.0),
            (9.5, 10.2),
        ]
    )
    Iexp = Interval.from_list(
        [
            (1.0, 2.3),
            (3.0, 4.2),
            (5.4, 6.9),
            (8.0, 10.2),
        ]
    )
    easy_symmetric_check(I1, I2, Iexp, op)

    I1 = Interval.from_list([(0.0, 1.0), (2.0, 3.0), (4.0, 5.0), (6.0, 7.0)])
    I2 = Interval.from_list([(10.0, 11.0), (12.0, 13.0), (14.0, 15.0), (16.0, 17.0)])

    Iexp = Interval.from_list(
        [
            (0.0, 1.0),
            (2.0, 3.0),
            (4.0, 5.0),
            (6.0, 7.0),
            (10.0, 11.0),
            (12.0, 13.0),
            (14.0, 15.0),
            (16.0, 17.0),
        ]
    )
    easy_symmetric_check(I1, I2, Iexp, op)

    I1 = Interval.from_list([(0.0, 1.0), (2.0, 3.0), (10.0, 11.0), (12.0, 13.0)])
    I2 = Interval.from_list([(1.0, 2.0), (3.0, 4.0), (11.0, 12.0), (13.0, 14.0)])
    Iexp = Interval.from_list([(0.0, 4.0), (10.0, 14.0)])
    easy_symmetric_check(I1, I2, Iexp, op)

    I1 = Interval.from_list([(0.0, 1.0), (1.0, 2.0), (10.0, 11.0), (11.0, 12.0)])
    I2 = Interval.from_list([(2.0, 3.0), (3.0, 4.0), (12.0, 13.0), (13.0, 14.0)])
    Iexp = Interval.from_list([(0.0, 4.0), (10.0, 14.0)])
    easy_symmetric_check(I1, I2, Iexp, op)


def test_difference():
    def op(x, y):
        return x.difference(y)

    I1 = Interval.from_list([(1.0, 2.3)])
    I2 = Interval.from_list([(1.7, 6.9)])
    Iexp = Interval.from_list([(1.0, 1.7)])
    easy_check(I1, I2, Iexp, op)

    I1 = Interval.from_list(
        [
            (1.0, 2.3),
            (3.0, 4.0),
            (5.6, 6.9),
            (8.0, 10.0),
            (12.0, 13.0),
        ]
    )
    I2 = Interval.from_list(
        [
            (1.7, 2.1),
            (3.2, 4.2),
            (5.4, 6.7),
            (8.2, 9.0),
            (9.5, 10.2),
        ]
    )
    Iexp = Interval.from_list(
        [
            (1.0, 1.7),
            (2.1, 2.3),
            (3.0, 3.2),
            (6.7, 6.9),
            (8.0, 8.2),
            (9.0, 9.5),
            (12.0, 13.0),
        ]
    )
    easy_check(I1, I2, Iexp, op)

    I1 = Interval.from_list([(1.0, 10.0)])
    I2 = Interval.from_list([(1.7, 6.9), (6.9, 8.4)])
    Iexp = Interval.from_list([(1.0, 1.7), (8.4, 10.0)])
    easy_check(I1, I2, Iexp, op)

    I1 = Interval.from_list([(2.0, 10.0)])
    I2 = Interval.from_list([(1.0, 20.0)])
    Iexp = Interval(np.array([]), np.array([]))
    easy_check(I1, I2, Iexp, op)

    I1 = Interval.from_list([(1.0, 3.0)])
    I2 = Interval.from_list([(3.0, 5.0)])
    easy_check(I1, I2, I1, op)

    I1 = Interval(1700.0, 1740.0)
    I2 = Interval(np.array([1716.0, 1722.5]), np.array([1722.0, 1740.0]))
    Iexp = Interval(np.array([1700.0, 1722.0]), np.array([1716.0, 1722.5]))
    easy_check(I1, I2, Iexp, op)

    I1 = Interval(1700.0, 1726.0)
    I2 = Interval(np.array([1716.0, 1722.0]), np.array([1722.0, 1730.0]))
    Iexp = Interval(1700.0, 1716.0)
    easy_check(I1, I2, Iexp, op)


# helper function
def easy_eq(interval1, interval2):
    return (
        len(interval1) == len(interval2)
        and np.allclose(interval1.start, interval2.start)
        and np.allclose(interval1.end, interval2.end)
    )


# helper function
def easy_str(interval):
    return str([(interval.start[i], interval.end[i]) for i in range(len(interval))])


# helper function
def easy_check(I1, I2, Iexp, op):
    assert easy_eq(op(I1, I2), Iexp), (
        f"Did not match \n"
        f"I1:     {easy_str(I1)}, \n"
        f"I2:     {easy_str(I2)}, \n"
        f"result: {easy_str(op(I1, I2))}, \n"
        f"expect: {easy_str(Iexp)}"
    )


# helper function
def easy_symmetric_check(I1, I2, Iexp, op):
    easy_check(I1, I2, Iexp, op)
    easy_check(I2, I1, Iexp, op)


def test_and_edge_cases():
    def op(x, y):
        return x & y

    empty = Interval(np.array([]), np.array([]))

    # both empty
    easy_symmetric_check(empty, empty, empty, op)

    # one empty
    I1 = Interval.from_list([(1.0, 2.0)])
    easy_symmetric_check(I1, empty, empty, op)

    # full containment: one interval fully inside another
    I1 = Interval.from_list([(0.0, 10.0)])
    I2 = Interval.from_list([(3.0, 5.0)])
    Iexp = Interval.from_list([(3.0, 5.0)])
    easy_symmetric_check(I1, I2, Iexp, op)

    # identical intervals
    I1 = Interval.from_list([(1.0, 3.0), (5.0, 7.0)])
    easy_symmetric_check(I1, I1, I1, op)

    # single-segment with many-segment: Data.slice() hot path
    I1 = Interval.from_list([(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)])
    I2 = Interval.from_list([(1.5, 4.5)])
    Iexp = Interval.from_list([(2.0, 3.0), (4.0, 4.5)])
    easy_check(I1, I2, Iexp, op)
    Iexp_rev = Interval.from_list([(2.0, 3.0), (4.0, 4.5)])
    easy_check(I2, I1, Iexp_rev, op)

    # point interval intersected with a containing interval
    point = Interval(np.array([2.0]), np.array([2.0]))
    other = Interval(np.array([1.0]), np.array([3.0]))
    Iexp = Interval(np.array([2.0]), np.array([2.0]))
    easy_symmetric_check(point, other, Iexp, op)


def test_or_edge_cases():
    def op(x, y):
        return x | y

    empty = Interval(np.array([]), np.array([]))

    # both empty
    easy_symmetric_check(empty, empty, empty, op)

    # one empty
    I1 = Interval.from_list([(1.0, 2.0)])
    easy_symmetric_check(I1, empty, I1, op)

    # full containment
    I1 = Interval.from_list([(0.0, 10.0)])
    I2 = Interval.from_list([(3.0, 5.0)])
    Iexp = Interval.from_list([(0.0, 10.0)])
    easy_symmetric_check(I1, I2, Iexp, op)

    # identical intervals
    I1 = Interval.from_list([(1.0, 3.0), (5.0, 7.0)])
    Iexp = Interval.from_list([(1.0, 3.0), (5.0, 7.0)])
    easy_symmetric_check(I1, I1, Iexp, op)

    # multiple containments in a row
    I1 = Interval.from_list([(0.0, 20.0)])
    I2 = Interval.from_list([(1.0, 3.0), (5.0, 7.0), (9.0, 11.0)])
    Iexp = Interval.from_list([(0.0, 20.0)])
    easy_symmetric_check(I1, I2, Iexp, op)

    # adjacent intervals with empty operand must still merge
    I1 = Interval.from_list([(0.0, 1.0), (1.0, 2.0)])
    Iexp = Interval.from_list([(0.0, 2.0)])
    easy_symmetric_check(I1, empty, Iexp, op)

    I1 = Interval.from_list([(0.0, 1.0), (1.0, 2.0), (5.0, 6.0), (6.0, 7.0)])
    Iexp = Interval.from_list([(0.0, 2.0), (5.0, 7.0)])
    easy_symmetric_check(I1, empty, Iexp, op)

    # adjacent self-union (doc example: adjacent | adjacent → merged)
    adjacent = Interval(np.array([1.0, 2.0]), np.array([2.0, 3.0]))
    Iexp = Interval.from_list([(1.0, 3.0)])
    easy_symmetric_check(adjacent, adjacent, Iexp, op)

    # point interval union
    point = Interval(np.array([2.0]), np.array([2.0]))
    other = Interval(np.array([1.0]), np.array([3.0]))
    Iexp = Interval.from_list([(1.0, 3.0)])
    easy_symmetric_check(point, other, Iexp, op)


def test_overlapping_input_raises():
    """Operations on non-disjoint or unsorted intervals must raise ValueError."""
    valid = Interval.from_list([(1.0, 2.0)])
    overlapping = Interval(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    unsorted = Interval(np.array([3.0, 1.0]), np.array([4.0, 2.0]))

    for bad in [overlapping, unsorted]:
        with pytest.raises(ValueError):
            bad | valid
        with pytest.raises(ValueError):
            valid | bad
        with pytest.raises(ValueError):
            bad & valid
        with pytest.raises(ValueError):
            valid & bad
        with pytest.raises(ValueError):
            bad.difference(valid)
        with pytest.raises(ValueError):
            valid.difference(bad)


def test_difference_edge_cases():
    def op(x, y):
        return x.difference(y)

    empty = Interval(np.array([]), np.array([]))

    # both empty
    easy_check(empty, empty, empty, op)

    # self empty
    I1 = Interval.from_list([(1.0, 2.0)])
    easy_check(empty, I1, empty, op)

    # other empty
    I1 = Interval.from_list([(1.0, 2.0)])
    easy_check(I1, empty, I1, op)

    # self fully contains other
    I1 = Interval.from_list([(0.0, 10.0)])
    I2 = Interval.from_list([(3.0, 5.0)])
    Iexp = Interval.from_list([(0.0, 3.0), (5.0, 10.0)])
    easy_check(I1, I2, Iexp, op)

    # identical intervals: difference should be empty
    I1 = Interval.from_list([(1.0, 3.0), (5.0, 7.0)])
    easy_check(I1, I1, empty, op)

    # no overlap
    I1 = Interval.from_list([(0.0, 1.0)])
    I2 = Interval.from_list([(5.0, 6.0)])
    easy_check(I1, I2, I1, op)


def test_dilate():
    data = Interval(np.array([1.0, 5.0, 11.0]), np.array([2.0, 7.0, 12.0]))

    result = data.dilate(0.5)
    expected = Interval(np.array([0.5, 4.5, 10.5]), np.array([2.5, 7.5, 12.5]))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    result = data.dilate(4.0)
    expected = Interval(np.array([-3.0, 3.5, 9.0]), np.array([3.5, 9.0, 16.0]))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    result = data.dilate(4.0, max_len=2.0)
    expected = Interval(np.array([0.5, 5.0, 10.5]), np.array([2.5, 7.0, 12.5]))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    data = Interval(np.array([]), np.array([]))

    result = data.dilate(0.5)
    expected = Interval(np.array([]), np.array([]))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)


def test_is_dijoint_is_sorted():
    # Test sorted and disjoint interval
    sorted_disjoint = Interval(np.array([1.0, 3.0, 5.0]), np.array([2.0, 4.0, 6.0]))
    assert sorted_disjoint.is_disjoint()
    assert sorted_disjoint.is_sorted()

    # Test not sorted but disjoint interval
    unsorted_disjoint = Interval(np.array([3.0, 1.0, 5.0]), np.array([4.0, 2.0, 6.0]))
    assert unsorted_disjoint.is_disjoint()
    assert not unsorted_disjoint.is_sorted()

    # Test not sorted and not disjoint interval
    unsorted_overlapping = Interval(
        np.array([3.0, 1.0, 2.0]), np.array([5.0, 4.0, 6.0])
    )
    assert not unsorted_overlapping.is_disjoint()
    assert not unsorted_overlapping.is_sorted()

    # Test sorted but not disjoint interval
    sorted_overlapping = Interval(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
    assert not sorted_overlapping.is_disjoint()
    assert sorted_overlapping.is_sorted()

    # Test edge case: interval of one point
    point_interval = Interval(np.array([1.0, 1.0, 3.0]), np.array([1.0, 3.0, 3.0]))
    assert point_interval.is_disjoint()
    assert point_interval.is_sorted()

    # Test edge case: mixed point and non-point intervals
    mixed_interval = Interval(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.5, 3.0, 5.0])
    )
    assert mixed_interval.is_disjoint()
    assert mixed_interval.is_sorted()

    # Test edge case: adjacent intervals
    adjacent_interval = Interval(np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0]))
    assert adjacent_interval.is_disjoint()
    assert adjacent_interval.is_sorted()

    # Test interval object with one interval
    single_interval = Interval(np.array([1.0]), np.array([2.0]))
    assert single_interval.is_disjoint()
    assert single_interval.is_sorted()

    # Test empty interval
    empty_interval = Interval(np.array([]), np.array([]))
    assert empty_interval.is_disjoint()
    assert empty_interval.is_sorted()


class TestIntervalCoalesce:
    def test_contiguous_intervals(self):
        data = Interval(
            start=np.array([0.0, 1.0, 2.0]),
            end=np.array([1.0, 2.0, 3.0]),
            go_cue_time=np.array([0.5, 1.5, 2.5]),
            drifting_gratings_dir=np.array([0, 45, 90]),
            timekeys=["start", "end", "go_cue_time"],
        )

        coalesced_data = data.coalesce()
        assert len(coalesced_data) == 1
        # only keep start and end
        assert len(coalesced_data.keys()) == 2
        np.testing.assert_allclose(coalesced_data.start, np.array([0.0]))
        np.testing.assert_allclose(coalesced_data.end, np.array([3.0]))

    def test_mixed_overlapping_and_separated(self):
        data = Interval(
            start=np.array([0.0, 1.0, 2.0, 4.0, 4.5, 5.0, 10.0]),
            end=np.array([0.5, 2.0, 2.5, 4.5, 5.0, 6.0, 11.0]),
        )

        coalesced_data = data.coalesce()
        assert len(coalesced_data) == 4
        np.testing.assert_allclose(
            coalesced_data.start, np.array([0.0, 1.0, 4.0, 10.0])
        )
        np.testing.assert_allclose(coalesced_data.end, np.array([0.5, 2.5, 6.0, 11.0]))

    def test_already_disjoint(self):
        data = Interval(
            start=np.array([0.0, 5.0, 10.0]),
            end=np.array([1.0, 6.0, 11.0]),
        )

        coalesced_data = data.coalesce()
        assert len(coalesced_data) == 3
        np.testing.assert_allclose(coalesced_data.start, np.array([0.0, 5.0, 10.0]))
        np.testing.assert_allclose(coalesced_data.end, np.array([1.0, 6.0, 11.0]))

    def test_empty_interval(self):
        data = Interval(start=np.array([]), end=np.array([]))
        coalesced_data = data.coalesce()
        assert len(coalesced_data) == 0
        np.testing.assert_array_equal(coalesced_data.start, np.array([]))
        np.testing.assert_array_equal(coalesced_data.end, np.array([]))

    def test_custom_eps(self):
        data = Interval(
            start=np.array([0.0, 1.001, 5.0]),
            end=np.array([1.0, 2.0, 6.0]),
        )

        # default eps=1e-6: gap of 0.001 is too large, no coalescing
        coalesced_default = data.coalesce()
        assert len(coalesced_default) == 3

        # eps=0.01: gap of 0.001 is within threshold, first two coalesce
        coalesced_custom = data.coalesce(eps=0.01)
        assert len(coalesced_custom) == 2
        np.testing.assert_allclose(coalesced_custom.start, np.array([0.0, 5.0]))
        np.testing.assert_allclose(coalesced_custom.end, np.array([2.0, 6.0]))

    def test_gap_exactly_at_eps(self):
        eps = 0.01
        data = Interval(
            start=np.array([0.0, 1.0 + eps]),
            end=np.array([1.0, 2.0]),
        )

        # gap == eps is NOT less than eps, so intervals stay separate
        coalesced_data = data.coalesce(eps=eps)
        assert len(coalesced_data) == 2
        np.testing.assert_allclose(coalesced_data.start, np.array([0.0, 1.0 + eps]))
        np.testing.assert_allclose(coalesced_data.end, np.array([1.0, 2.0]))

    def test_gap_just_under_eps(self):
        eps = 0.01
        gap = eps - 1e-10
        data = Interval(
            start=np.array([0.0, 1.0 + gap]),
            end=np.array([1.0, 2.0]),
        )

        # gap < eps, so intervals coalesce
        coalesced_data = data.coalesce(eps=eps)
        assert len(coalesced_data) == 1
        np.testing.assert_allclose(coalesced_data.start, np.array([0.0]))
        np.testing.assert_allclose(coalesced_data.end, np.array([2.0]))

    def test_negative_eps_raises(self):
        data = Interval(
            start=np.array([0.0, 2.0]),
            end=np.array([1.0, 3.0]),
        )
        with pytest.raises(ValueError, match="eps must be non-negative"):
            data.coalesce(eps=-0.1)


def test_subdivide():
    interval = Interval(start=np.array([0.0]), end=np.array([10.0]))
    result = interval.subdivide(2.0)
    expected = Interval(
        start=np.array([0.0, 2.0, 4.0, 6.0, 8.0]),
        end=np.array([2.0, 4.0, 6.0, 8.0, 10.0]),
    )
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    interval = Interval(
        start=np.array([0.0, 20.0]),
        end=np.array([10.0, 30.0]),
    )
    result = interval.subdivide(2.5)
    expected = Interval(
        start=np.array([0.0, 2.5, 5.0, 7.5, 20.0, 22.5, 25.0, 27.5]),
        end=np.array([2.5, 5.0, 7.5, 10.0, 22.5, 25.0, 27.5, 30.0]),
    )
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    interval = Interval(start=np.array([0.0]), end=np.array([10.5]))
    result = interval.subdivide(3.0)
    expected = Interval(
        start=np.array([0.0, 3.0, 6.0, 9.0]),
        end=np.array([3.0, 6.0, 9.0, 10.5]),
    )
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    interval = Interval(start=np.array([0.0]), end=np.array([0.5]))
    result = interval.subdivide(2.0)
    expected = Interval(start=np.array([0.0]), end=np.array([0.5]))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    interval = Interval(start=np.array([]), end=np.array([]))
    result = interval.subdivide(2.0)
    expected = Interval(start=np.array([]), end=np.array([]))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    interval = Interval(start=np.array([0.0]), end=np.array([2.0]))
    result = interval.subdivide(2.0)
    expected = Interval(start=np.array([0.0]), end=np.array([2.0]))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)


def test_subdivide_drop_short():
    interval = Interval(start=np.array([0.0]), end=np.array([10.5]))
    result = interval.subdivide(3.0, drop_short=False)
    expected = Interval(
        start=np.array([0.0, 3.0, 6.0, 9.0]),
        end=np.array([3.0, 6.0, 9.0, 10.5]),
    )
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    interval = Interval(start=np.array([0.0]), end=np.array([10.5]))
    result = interval.subdivide(3.0, drop_short=True)
    expected = Interval(
        start=np.array([0.0, 3.0, 6.0]),
        end=np.array([3.0, 6.0, 9.0]),
    )
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    interval = Interval(start=np.array([0.0, 20.0]), end=np.array([10.5, 25.0]))
    result = interval.subdivide(3.0, drop_short=True)
    expected = Interval(
        start=np.array([0.0, 3.0, 6.0, 20.0]),
        end=np.array([3.0, 6.0, 9.0, 23.0]),
    )
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)

    interval = Interval(start=np.array([0.0]), end=np.array([0.5]))
    result = interval.subdivide(2.0, drop_short=True)
    expected = Interval(start=np.array([]), end=np.array([]))
    np.testing.assert_allclose(result.start, expected.start)
    np.testing.assert_allclose(result.end, expected.end)


def test_subdivide_attributes_preservation():
    interval = Interval(
        start=np.array([0.0, 20.0]),
        end=np.array([6.0, 26.0]),
        trial_id=np.array([1, 2]),
        condition=np.array(["A", "B"]),
        timekeys=["start", "end"],
    )
    result = interval.subdivide(2.0)

    expected_start = np.array([0.0, 2.0, 4.0, 20.0, 22.0, 24.0])
    expected_end = np.array([2.0, 4.0, 6.0, 22.0, 24.0, 26.0])
    expected_trial_id = np.array([1, 1, 1, 2, 2, 2])
    expected_condition = np.array(["A", "A", "A", "B", "B", "B"])

    np.testing.assert_allclose(result.start, expected_start)
    np.testing.assert_allclose(result.end, expected_end)
    np.testing.assert_array_equal(result.trial_id, expected_trial_id)
    np.testing.assert_array_equal(result.condition, expected_condition)

    interval = Interval(
        start=np.array([0.0]),
        end=np.array([5.5]),
        session_id=np.array([42]),
        timekeys=["start", "end"],
    )
    result = interval.subdivide(2.0, drop_short=False)

    expected_start = np.array([0.0, 2.0, 4.0])
    expected_end = np.array([2.0, 4.0, 5.5])
    expected_session_id = np.array([42, 42, 42])

    np.testing.assert_allclose(result.start, expected_start)
    np.testing.assert_allclose(result.end, expected_end)
    np.testing.assert_array_equal(result.session_id, expected_session_id)

    interval = Interval(
        start=np.array([0.0]),
        end=np.array([5.5]),
        session_id=np.array([42]),
        timekeys=["start", "end"],
    )
    result = interval.subdivide(2.0, drop_short=True)

    expected_start = np.array([0.0, 2.0])
    expected_end = np.array([2.0, 4.0])
    expected_session_id = np.array([42, 42])

    np.testing.assert_allclose(result.start, expected_start)
    np.testing.assert_allclose(result.end, expected_end)
    np.testing.assert_array_equal(result.session_id, expected_session_id)


def test_subdivide_empty_interval_preserves_attributes():
    interval = Interval(
        start=np.array([]),
        end=np.array([]),
        trial_id=np.array([], dtype=int),
        condition=np.array([], dtype=str),
        timekeys=["start", "end"],
    )
    result = interval.subdivide(2.0)

    assert len(result) == 0
    np.testing.assert_allclose(result.start, np.array([]))
    np.testing.assert_allclose(result.end, np.array([]))
    assert "trial_id" in result.keys()
    assert "condition" in result.keys()
    assert len(result.trial_id) == 0
    assert len(result.condition) == 0
    assert result.timekeys() == ["start", "end"]


def test_subdivide_timekeys_preservation():
    interval = Interval(
        start=np.array([0.0, 10.0]),
        end=np.array([4.0, 14.0]),
        go_cue_time=np.array([1.0, 11.0]),
        timekeys=["start", "end", "go_cue_time"],
    )
    result = interval.subdivide(2.0)

    expected_start = np.array([0.0, 2.0, 10.0, 12.0])
    expected_end = np.array([2.0, 4.0, 12.0, 14.0])
    expected_go_cue_time = np.array([1.0, 1.0, 11.0, 11.0])

    np.testing.assert_allclose(result.start, expected_start)
    np.testing.assert_allclose(result.end, expected_end)
    np.testing.assert_array_equal(result.go_cue_time, expected_go_cue_time)
    assert "go_cue_time" in result.timekeys()


class TestPointIntervals:
    """Point intervals (start == end) must be handled correctly."""

    # -- union ---------------------------------------------------------

    def test_union_point_or_empty_is_identity(self):
        point = Interval(np.array([5.0]), np.array([5.0]))
        empty = Interval(np.array([]), np.array([]))
        easy_symmetric_check(point, empty, point, lambda x, y: x | y)

    def test_union_two_distinct_points(self):
        p1 = Interval(np.array([1.0]), np.array([1.0]))
        p2 = Interval(np.array([3.0]), np.array([3.0]))
        result = p1 | p2
        assert len(result) == 2
        np.testing.assert_allclose(result.start, [1.0, 3.0])
        np.testing.assert_allclose(result.end, [1.0, 3.0])

    def test_union_point_absorbed_by_range(self):
        point = Interval(np.array([2.0]), np.array([2.0]))
        rng = Interval(np.array([1.0]), np.array([3.0]))
        expected = Interval.from_list([(1.0, 3.0)])
        easy_symmetric_check(point, rng, expected, lambda x, y: x | y)

    def test_union_duplicate_points_merge(self):
        p = Interval(np.array([2.0]), np.array([2.0]))
        result = p | p
        assert len(result) == 1
        assert result.start[0] == 2.0 and result.end[0] == 2.0

    # -- intersection --------------------------------------------------

    def test_intersect_point_with_containing_range(self):
        point = Interval(np.array([2.0]), np.array([2.0]))
        rng = Interval(np.array([1.0]), np.array([3.0]))
        expected = Interval(np.array([2.0]), np.array([2.0]))
        easy_symmetric_check(point, rng, expected, lambda x, y: x & y)

    def test_intersect_point_with_point_same(self):
        p = Interval(np.array([2.0]), np.array([2.0]))
        expected = Interval(np.array([2.0]), np.array([2.0]))
        easy_symmetric_check(p, p, expected, lambda x, y: x & y)

    def test_intersect_point_with_point_different(self):
        p1 = Interval(np.array([1.0]), np.array([1.0]))
        p2 = Interval(np.array([3.0]), np.array([3.0]))
        empty = Interval(np.array([]), np.array([]))
        easy_symmetric_check(p1, p2, empty, lambda x, y: x & y)

    def test_intersect_point_outside_range(self):
        point = Interval(np.array([5.0]), np.array([5.0]))
        rng = Interval(np.array([1.0]), np.array([3.0]))
        empty = Interval(np.array([]), np.array([]))
        easy_symmetric_check(point, rng, empty, lambda x, y: x & y)

    def test_intersect_point_at_range_boundary(self):
        point = Interval(np.array([3.0]), np.array([3.0]))
        rng = Interval(np.array([1.0]), np.array([3.0]))
        expected = Interval(np.array([3.0]), np.array([3.0]))
        easy_symmetric_check(point, rng, expected, lambda x, y: x & y)

    def test_intersect_point_at_range_start(self):
        point = Interval(np.array([1.0]), np.array([1.0]))
        rng = Interval(np.array([1.0]), np.array([5.0]))
        expected = Interval(np.array([1.0]), np.array([1.0]))
        easy_symmetric_check(point, rng, expected, lambda x, y: x & y)

    def test_intersect_point_with_multi_segment(self):
        """Exact repro from issue #110: point & multi-segment must be commutative."""
        x = Interval(0, 1) | Interval(3, 10)
        y = Interval(5, 5)
        expected = Interval(np.array([5.0]), np.array([5.0]))
        easy_symmetric_check(x, y, expected, lambda a, b: a & b)

    def test_intersect_point_with_multi_segment_at_boundary(self):
        """Point at the exact end of a segment in a multi-segment interval."""
        x = Interval.from_list([(0.0, 5.0), (7.0, 10.0)])
        point_at_end = Interval(np.array([5.0]), np.array([5.0]))
        expected = Interval(np.array([5.0]), np.array([5.0]))
        easy_symmetric_check(x, point_at_end, expected, lambda a, b: a & b)

    def test_intersect_point_with_multi_segment_at_start(self):
        """Point at the exact start of a segment in a multi-segment interval."""
        x = Interval.from_list([(0.0, 5.0), (7.0, 10.0)])
        point_at_start = Interval(np.array([7.0]), np.array([7.0]))
        expected = Interval(np.array([7.0]), np.array([7.0]))
        easy_symmetric_check(x, point_at_start, expected, lambda a, b: a & b)

    def test_intersect_point_outside_multi_segment(self):
        """Point in a gap of a multi-segment interval → empty."""
        x = Interval.from_list([(0.0, 3.0), (7.0, 10.0)])
        point_in_gap = Interval(np.array([5.0]), np.array([5.0]))
        empty = Interval(np.array([]), np.array([]))
        easy_symmetric_check(x, point_in_gap, empty, lambda a, b: a & b)

    def test_intersect_multiple_points_with_range(self):
        """Multiple point intervals intersected with a range."""
        points = Interval(np.array([1.0, 5.0, 9.0]), np.array([1.0, 5.0, 9.0]))
        rng = Interval.from_list([(0.0, 2.0), (4.0, 6.0)])
        expected = Interval(np.array([1.0, 5.0]), np.array([1.0, 5.0]))
        easy_symmetric_check(points, rng, expected, lambda a, b: a & b)

    def test_intersect_touching_segments_no_false_point(self):
        """Boundary-touching non-point intervals must NOT produce a false point."""
        I1 = Interval.from_list([(0.0, 5.0)])
        I2 = Interval.from_list([(5.0, 10.0)])
        empty = Interval(np.array([]), np.array([]))
        easy_symmetric_check(I1, I2, empty, lambda a, b: a & b)

    def test_intersect_mixed_points_and_ranges(self):
        """Both operands contain a mix of point and non-point intervals."""
        I1 = Interval(np.array([1.0, 3.0, 5.0]), np.array([2.0, 3.0, 7.0]))
        I2 = Interval(np.array([0.0, 3.0, 6.0]), np.array([1.5, 4.0, 6.0]))
        expected = Interval(np.array([1.0, 3.0, 6.0]), np.array([1.5, 3.0, 6.0]))
        easy_symmetric_check(I1, I2, expected, lambda a, b: a & b)

    def test_intersect_multiple_points_vs_multiple_points(self):
        """Both operands are all point intervals."""
        p1 = Interval(np.array([1.0, 3.0, 5.0]), np.array([1.0, 3.0, 5.0]))
        p2 = Interval(np.array([2.0, 3.0, 4.0, 5.0]), np.array([2.0, 3.0, 4.0, 5.0]))
        expected = Interval(np.array([3.0, 5.0]), np.array([3.0, 5.0]))
        easy_symmetric_check(p1, p2, expected, lambda a, b: a & b)

    def test_intersect_one_range_containing_many(self):
        """One large interval fully contains many segments from the other."""
        big = Interval.from_list([(0.0, 100.0)])
        many = Interval.from_list(
            [(1.0, 2.0), (10.0, 20.0), (50.0, 60.0), (90.0, 95.0)]
        )
        easy_symmetric_check(big, many, many, lambda a, b: a & b)

    def test_intersect_asymmetric_segment_counts(self):
        """Highly asymmetric: 1 segment vs many, with partial overlaps."""
        one = Interval.from_list([(2.5, 7.5)])
        many = Interval.from_list(
            [
                (0.0, 1.0),
                (2.0, 3.0),
                (4.0, 5.0),
                (6.0, 7.0),
                (8.0, 9.0),
            ]
        )
        expected = Interval.from_list([(2.5, 3.0), (4.0, 5.0), (6.0, 7.0)])
        easy_symmetric_check(one, many, expected, lambda a, b: a & b)

    def test_intersect_point_between_segments(self):
        """Point sitting in the gap between two segments → empty."""
        segments = Interval.from_list([(0.0, 3.0), (5.0, 8.0)])
        point = Interval(np.array([4.0]), np.array([4.0]))
        empty = Interval(np.array([]), np.array([]))
        easy_symmetric_check(segments, point, empty, lambda a, b: a & b)

    def test_intersect_multi_segment_touching_no_false_point(self):
        """Multi-segment boundaries that touch must not create false points."""
        I1 = Interval.from_list([(0.0, 3.0), (6.0, 9.0)])
        I2 = Interval.from_list([(3.0, 6.0), (9.0, 12.0)])
        empty = Interval(np.array([]), np.array([]))
        easy_symmetric_check(I1, I2, empty, lambda a, b: a & b)

    # -- difference ----------------------------------------------------

    def test_difference_point_minus_covering_range(self):
        point = Interval(np.array([2.0]), np.array([2.0]))
        rng = Interval(np.array([1.0]), np.array([3.0]))
        empty = Interval(np.array([]), np.array([]))
        easy_check(point, rng, empty, lambda x, y: x.difference(y))

    def test_difference_point_minus_same_point(self):
        p = Interval(np.array([2.0]), np.array([2.0]))
        empty = Interval(np.array([]), np.array([]))
        easy_check(p, p, empty, lambda x, y: x.difference(y))

    def test_difference_point_minus_disjoint(self):
        point = Interval(np.array([5.0]), np.array([5.0]))
        rng = Interval(np.array([1.0]), np.array([3.0]))
        easy_check(point, rng, point, lambda x, y: x.difference(y))

    def test_difference_range_minus_inner_point(self):
        rng = Interval(np.array([1.0]), np.array([3.0]))
        point = Interval(np.array([2.0]), np.array([2.0]))
        expected = Interval.from_list([(1.0, 2.0), (2.0, 3.0)])
        easy_check(rng, point, expected, lambda x, y: x.difference(y))

    def test_difference_point_minus_empty(self):
        point = Interval(np.array([2.0]), np.array([2.0]))
        empty = Interval(np.array([]), np.array([]))
        easy_check(point, empty, point, lambda x, y: x.difference(y))

    def test_difference_multiple_points_minus_some(self):
        points = Interval(np.array([1.0, 3.0, 5.0]), np.array([1.0, 3.0, 5.0]))
        other = Interval(np.array([3.0]), np.array([3.0]))
        result = points.difference(other)
        assert len(result) == 2
        np.testing.assert_allclose(result.start, [1.0, 5.0])
        np.testing.assert_allclose(result.end, [1.0, 5.0])


class TestIntervalCoercion:
    def test_list(self):
        data = Interval(
            start=[0.0, 1.0, 2.0],
            end=[1.0, 2.0, 3.0],
            go_cue_time=[0.5, 1.5, 2.5],
        )
        assert isinstance(data.start, np.ndarray)
        assert isinstance(data.end, np.ndarray)
        assert isinstance(data.go_cue_time, np.ndarray)
        np.testing.assert_array_equal(data.start, np.array([0.0, 1.0, 2.0]))
        assert len(data) == 3

    def test_tuple(self):
        data = Interval(
            start=(0.0, 1.0, 2.0),
            end=(1.0, 2.0, 3.0),
        )
        assert isinstance(data.start, np.ndarray)
        assert isinstance(data.end, np.ndarray)
        np.testing.assert_array_equal(data.end, np.array([1.0, 2.0, 3.0]))

    def test_scalar(self):
        data = Interval(0.0, 1.0)
        assert isinstance(data.start, np.ndarray)
        assert isinstance(data.end, np.ndarray)
        assert data.start[0] == 0.0
        assert data.end[0] == 1.0

    def test_pandas_series(self):
        data = Interval(
            start=pd.Series([0.0, 1.0, 2.0]),
            end=pd.Series([1.0, 2.0, 3.0]),
            go_cue_time=pd.Series([0.5, 1.5, 2.5]),
        )
        assert isinstance(data.start, np.ndarray)
        assert isinstance(data.end, np.ndarray)
        assert isinstance(data.go_cue_time, np.ndarray)
        np.testing.assert_array_equal(data.start, np.array([0.0, 1.0, 2.0]))


def test_interval_timekeys_converted_to_float64():
    data = Interval(
        start=[0, 1, 2],
        end=[1, 2, 3],
        go_cue_time=[1, 2, 3],
        trial_id=[0, 1, 2],
        timekeys=["go_cue_time"],
    )
    for key in data.timekeys():
        assert getattr(data, key).dtype == np.float64
    assert data.trial_id.dtype == np.int64

    for key in data.timekeys():
        setattr(data, key, np.array([2, 3, 4]))
        assert getattr(data, key).dtype == np.float64


def test_interval_register_timekey_converts_to_float64():
    data = Interval(start=[0, 1, 2], end=[1, 2, 3], go_cue_time=[1, 2, 3])
    data.register_timekey("go_cue_time")
    assert data.go_cue_time.dtype == np.float64
    np.testing.assert_allclose(data.go_cue_time, [1.0, 2.0, 3.0])


def test_lazy_interval_register_loaded_timekey_converts_to_float64(test_filepath):
    data = Interval(
        start=[0, 1, 2],
        end=[1, 2, 3],
        go_cue_time=[1, 2, 3],
        trial_id=[0, 1, 2],
    )
    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        data = LazyInterval.from_hdf5(f)
        data.go_cue_time  # noqa: B018  # load
        data.register_timekey("go_cue_time")

        assert data.__dict__["go_cue_time"].dtype == np.float64
        assert isinstance(data.__dict__["trial_id"], h5py.Dataset)

        sliced = data.slice(1.0, 2.0)
        np.testing.assert_allclose(sliced.go_cue_time, [1.0])


def test_lazy_interval_register_unloaded_timekey_requires_float64(test_filepath):
    data = Interval(
        start=[0, 1, 2],
        end=[1, 2, 3],
        go_cue_time=[1, 2, 3],
        stim_time=[1.0, 2.0, 3.0],
    )
    with h5py.File(test_filepath, "w") as f:
        data.to_hdf5(f)

    with h5py.File(test_filepath, "r") as f:
        data = LazyInterval.from_hdf5(f)

        with pytest.raises(ValueError, match="not been loaded"):
            data.register_timekey("go_cue_time")
        assert "go_cue_time" not in data.timekeys()
        assert isinstance(data.__dict__["go_cue_time"], h5py.Dataset)

        data.register_timekey("stim_time")
        assert "stim_time" in data.timekeys()
        assert isinstance(data.__dict__["stim_time"], h5py.Dataset)
        assert data.stim_time.dtype == np.float64


def test_interval_int_timekeys_beyond_float64_precision_raise():
    too_big = 2**53 + 3  # rounds to 2**53 + 4 in float64
    match = r"2\*\*53"

    # scalar and array start/end, positive and negative
    with pytest.raises(ValueError, match=match):
        Interval(start=0, end=too_big)
    with pytest.raises(ValueError, match=match):
        Interval(start=np.array([-too_big]), end=np.array([0]))

    # extra timekey passed at construction
    with pytest.raises(ValueError, match=match):
        Interval(
            start=[0, 1], end=[1, 2], go_cue_time=[0, too_big], timekeys=["go_cue_time"]
        )

    # setattr leaves the old value untouched
    data = Interval(start=[0, 1], end=[1, 2], go_cue_time=[0, too_big])
    with pytest.raises(ValueError, match=match):
        data.end = np.array([1, too_big])
    np.testing.assert_array_equal(data.end, [1.0, 2.0])

    # register_timekey leaves the attribute unregistered and unconverted
    with pytest.raises(ValueError, match=match):
        data.register_timekey("go_cue_time")
    assert "go_cue_time" not in data.timekeys()
    assert data.go_cue_time[1] == too_big


def test_interval_uint64_timekeys_beyond_float64_range_raise():
    # the largest uint64 rounds up to 2**64, which overflows when cast back
    with pytest.raises(ValueError, match=r"2\*\*53"):
        Interval(start=np.array([0], dtype=np.uint64), end=np.array([2**64 - 1]))


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
    reason="longdouble has no more precision than float64 on this platform",
)
def test_interval_longdouble_timekeys_beyond_float64_precision_raise():
    too_big = np.longdouble(2**53 + 3)  # exact in longdouble, rounds in float64
    with pytest.raises(ValueError, match="exactly"):
        Interval(start=np.array([0, 1], dtype=np.longdouble), end=[1, too_big])

    # values that float64 represents exactly are accepted
    data = Interval(
        start=np.array([0, 2**53], dtype=np.longdouble),
        end=np.array([0.5, 2**53 + 4], dtype=np.longdouble),
    )
    assert data.end.dtype == np.float64
    assert data.end[1] == 2**53 + 4


def test_interval_int_and_scalar_timekeys_converted_exactly():
    # values at the float64 precision limit are kept exactly
    data = Interval(start=np.array([-(2**53), 0]), end=np.array([0, 2**53]))
    assert data.start.dtype == np.float64
    assert data.start[0] == -(2**53)
    assert data.end[1] == 2**53

    # python and numpy scalars become 1D float64 arrays
    for start, end in [(0, 1), (np.int64(0), np.int64(1)), (np.float32(0.5), 1.5)]:
        data = Interval(start=start, end=end)
        assert data.start.shape == data.end.shape == (1,)
        assert data.start.dtype == data.end.dtype == np.float64
        np.testing.assert_allclose(data.end, [float(end)])
