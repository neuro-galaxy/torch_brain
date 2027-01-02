import copy
import logging
import os
import tempfile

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


@pytest.mark.parametrize(
    "strings",
    [
        ["value%", "a.b-c/d_", "a\tb\nc"],
        ["été", "garçon", "the"],
        ["你好", "", "😀"],
    ],
    ids=["ascii", "french", "chinese-and-emoji"],
)
def test_unicode_arrays(test_filepath, strings):
    unicode_array = np.array(strings)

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
        empty = lazy_data.c_timeseries.slice(10.0, 11.0)
        assert len(empty.x) == 0
        assert empty.x.dtype.kind == "U"

        np.testing.assert_array_equal(lazy_data.a_arraydict.x[:], unicode_array)
        np.testing.assert_array_equal(lazy_data.b_intervals.x[:], unicode_array)
        np.testing.assert_array_equal(lazy_data.c_timeseries.x[:], unicode_array)
        np.testing.assert_array_equal(lazy_data.d_timeseries.x[:], unicode_array)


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


class TestAtomicSave:
    def test_failed_save_keeps_existing_file(self, tmp_path):
        path = tmp_path / "data.h5"
        Data(x=np.arange(3)).save(path)
        original_bytes = path.read_bytes()

        # object arrays have no HDF5 equivalent, so this fails after `x` is written
        unsaveable = Data(x=np.arange(5), y=np.array([object()]))
        with pytest.raises(TypeError, match="no native HDF5 equivalent"):
            unsaveable.save(path)

        assert path.read_bytes() == original_bytes
        assert list(tmp_path.iterdir()) == [path]  # no leftover temporary file

    def test_open_reader_keeps_seeing_old_data(self, tmp_path):
        path = tmp_path / "data.h5"
        old, new = np.full(1000, 1.0), np.full(1000, 2.0)
        Data(units=ArrayDict(x=old)).save(path)

        with Data.load(path) as reader:
            Data(units=ArrayDict(x=new)).save(path)
            np.testing.assert_array_equal(reader.units.x, old)

        with Data.load(path) as reloaded:
            np.testing.assert_array_equal(reloaded.units.x, new)

    @pytest.mark.parametrize("target_exists", [True, False])
    def test_save_through_symlink_writes_to_target(self, tmp_path, target_exists):
        target = tmp_path / "target.h5"
        link = tmp_path / "link.h5"
        link.symlink_to(target)
        if target_exists:
            Data(x=1).save(target)

        Data(x=2).save(link)

        assert link.is_symlink()
        assert Data.load(target, lazy=False).x == 2

    def test_nonexistent_parent_raises(self, tmp_path):
        path = tmp_path / "data.h5"
        Data(x=1).save(path)

        # `missing/..` must not be simplified away, as that would overwrite data.h5
        with pytest.raises(FileNotFoundError):
            Data(x=2).save(tmp_path / "missing" / ".." / "data.h5")

        assert Data.load(path, lazy=False).x == 1

    def test_long_filename(self, tmp_path):
        # 255 bytes is the filename limit on most filesystems
        path = tmp_path / ("a" * 252 + ".h5")
        Data(x=1).save(path)
        assert Data.load(path, lazy=False).x == 1

    @pytest.mark.skipif(os.name != "posix", reason="Requires POSIX permissions")
    def test_overwrite_preserves_permissions(self, tmp_path):
        path = tmp_path / "data.h5"
        Data(x=1).save(path)
        path.chmod(0o600)

        Data(x=2).save(path)

        assert path.stat().st_mode & 0o777 == 0o600
        assert Data.load(path, lazy=False).x == 2

    @pytest.mark.skipif(os.name != "posix", reason="Requires POSIX permissions")
    def test_overwrite_preserves_group(self, tmp_path):
        path = tmp_path / "data.h5"
        Data(x=1).save(path)
        other_groups = set(os.getgroups()) - {path.stat().st_gid}
        if not other_groups:
            pytest.skip("User is only in one group")  # ty: ignore[invalid-argument-type, too-many-positional-arguments]
        gid = other_groups.pop()
        os.chown(path, -1, gid)

        Data(x=2).save(path)

        assert path.stat().st_gid == gid

    @pytest.mark.skipif(os.name != "posix", reason="Requires POSIX permissions")
    def test_overwrite_succeeds_if_group_cannot_be_preserved(
        self, tmp_path, monkeypatch
    ):
        def chown(*args):
            raise PermissionError

        path = tmp_path / "data.h5"
        Data(x=1).save(path)
        monkeypatch.setattr(os, "chown", chown)

        Data(x=2).save(path)

        assert Data.load(path, lazy=False).x == 2

    def test_read_only_file_is_preserved(self, tmp_path):
        path = tmp_path / "data.h5"
        Data(x=1).save(path)
        path.chmod(0o444)
        if os.access(path, os.W_OK):
            pytest.skip("Process can write to read-only files")  # ty: ignore[invalid-argument-type, too-many-positional-arguments]
        original_bytes = path.read_bytes()

        with pytest.raises(PermissionError):
            Data(x=2).save(path)

        assert path.read_bytes() == original_bytes

    @pytest.mark.skipif(os.name != "posix", reason="Requires POSIX permissions")
    def test_non_atomic_save_in_read_only_directory(self, tmp_path):
        # One use-case of non-atomic saves is overwriting a writable file inside a
        # read-only directory. Atomic saves fail there, since they need to create a
        # temporary file in the directory. This confirms both behaviors.
        path = tmp_path / "data.h5"
        Data(x=1).save(path)
        tmp_path.chmod(0o555)
        try:
            if os.access(tmp_path, os.W_OK):
                pytest.skip("Process can write to read-only directories")  # ty: ignore[invalid-argument-type, too-many-positional-arguments]

            with pytest.raises(PermissionError):
                Data(x=2).save(path)
            assert Data.load(path, lazy=False).x == 1

            Data(x=2).save(path, atomic=False)
            assert Data.load(path, lazy=False).x == 2
        finally:
            tmp_path.chmod(0o755)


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
