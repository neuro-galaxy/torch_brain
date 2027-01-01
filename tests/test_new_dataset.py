import os
from datetime import datetime
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest

from torch_brain.data import (
    ArrayDict,
    BrainsetDescription,
    Data,
    Interval,
    IrregularTimeSeries,
    RegularTimeSeries,
    SessionDescription,
    SubjectDescription,
)
from torch_brain.datasets import (
    Dataset,
    DatasetIndex,
    MultiChannelDatasetMixin,
    NestedDataset,
    SpikingDatasetMixin,
)


def create_spiking_data(brainset_id, subject_id, session_id, length):
    num_spikes = np.random.randint(5, int(length * 20))
    num_units = np.random.randint(1, num_spikes)
    return Data(
        brainset=BrainsetDescription(
            id=brainset_id,
            origin_version="1.0.0",
            derived_version="1.0.0",
            source="https://mock.org",
            description="mock description",
        ),
        subject=SubjectDescription(subject_id),
        session=SessionDescription(session_id, datetime.now()),
        spikes=IrregularTimeSeries(
            timestamps=np.sort(np.random.uniform(0, length, num_spikes)),
            unit_index=np.random.randint(0, num_units, num_spikes),
            domain="auto",
        ),
        units=ArrayDict(id=np.array([f"unit_{i}" for i in range(num_units)])),
        lfp=RegularTimeSeries(
            sampling_rate=10.0,
            value=np.random.normal(0.0, 1.0, (int(length * 10.0), 30)),
        ),
        domain=Interval(0, length),
    )


def create_multichannel_data(
    brainset_id, subject_id, session_id, length, sampling_rate=256.0
):
    n_channels = 3
    return Data(
        brainset=BrainsetDescription(
            id=brainset_id,
            origin_version="1.0.0",
            derived_version="1.0.0",
            source="https://mock.org",
            description="mock description",
        ),
        subject=SubjectDescription(subject_id),
        session=SessionDescription(session_id, datetime.now()),
        multichannel_data=RegularTimeSeries(
            sampling_rate=sampling_rate,
            value=np.random.normal(0.0, 1.0, (int(length * sampling_rate), n_channels)),
        ),
        channels=ArrayDict(
            id=np.array([f"ch{i}" for i in range(n_channels)]),
            name=np.array([f"C{i}" for i in range(n_channels)]),
            included=np.array([True, False, True]),
            localization_L=np.array([1.0, 2.0, 3.0]),
            localization_I=np.array([4.0, 5.0, 6.0]),
            localization_P=np.array([7.0, 8.0, 9.0]),
        ),
        domain=Interval(0, length),
    )


@pytest.fixture
def dummy_spiking_brainset(tmp_path):
    BRAINSET_ID = "mock_brainset"
    store_path = tmp_path / BRAINSET_ID
    os.makedirs(store_path, exist_ok=True)

    data = create_spiking_data(BRAINSET_ID, "alice", "session1", 1.0)
    data.save(store_path / f"{data.session.id}.h5")

    data = create_spiking_data(BRAINSET_ID, "bob", "session2", 1.5)
    data.save(store_path / f"{data.session.id}.h5")

    data = create_spiking_data(BRAINSET_ID, "bob", "session3", 0.9)
    data.save(store_path / f"{data.session.id}.h5")

    data = create_spiking_data(BRAINSET_ID, "charlie", "session4", 2.0)
    data.save(store_path / f"{data.session.id}.h5")

    return store_path


@pytest.fixture
def dummy_multichannel_brainset(tmp_path):
    BRAINSET_ID = "mock_multichannel_brainset"
    store_path = tmp_path / BRAINSET_ID
    os.makedirs(store_path, exist_ok=True)

    data = create_multichannel_data(BRAINSET_ID, "alice", "session1", 1.0)
    data.save(store_path / f"{data.session.id}.h5")

    data = create_multichannel_data(BRAINSET_ID, "bob", "session2", 1.2)
    data.save(store_path / f"{data.session.id}.h5")

    return store_path


class TestDataset:
    def test_recording_discovery(self, dummy_spiking_brainset):
        # When recording ids are not specified, root is a string
        ds = Dataset(str(dummy_spiking_brainset))
        expected_rec_ids = ["session1", "session2", "session3", "session4"]
        assert ds.recording_ids == expected_rec_ids

        # When recording ids are not specified
        ds = Dataset(dummy_spiking_brainset)
        expected_rec_ids = ["session1", "session2", "session3", "session4"]
        assert ds.recording_ids == expected_rec_ids

        # When recording ids are specified
        ds = Dataset(dummy_spiking_brainset, recording_ids=["session1", "session3"])
        expected_rec_ids = ["session1", "session3"]
        assert ds.recording_ids == expected_rec_ids

        # Test that recording ids are sorted
        ds = Dataset(dummy_spiking_brainset, recording_ids=["session3", "session1"])
        expected_rec_ids = ["session1", "session3"]
        assert ds.recording_ids == expected_rec_ids

    def test_duplicate_recording_ids(self, dummy_spiking_brainset):
        rids = ["session3", "session1", "session3"]
        with patch("torch_brain.datasets.dataset.h5py", wraps=h5py) as mock_h5py:
            ds = Dataset(dummy_spiking_brainset, recording_ids=rids)
        assert ds.recording_ids == ["session1", "session3"]
        assert mock_h5py.File.call_count == 2

    def test_incorrect_paths(self, dummy_spiking_brainset):
        with pytest.raises(ValueError, match="No recordings found at"):
            Dataset("idonotexist")

        with pytest.raises(FileNotFoundError):
            Dataset(dummy_spiking_brainset, recording_ids=["session1", "nonexistent"])

    def test_get_recording(self, dummy_spiking_brainset):
        ds = Dataset(dummy_spiking_brainset)
        rec = ds.get_recording("session1")
        assert isinstance(rec, Data)
        assert rec.session.id == "session1"
        assert rec.subject.id == "alice"

        ds = Dataset(dummy_spiking_brainset, keep_files_open=False)
        rec = ds.get_recording("session2")
        assert isinstance(rec, Data)
        assert rec.session.id == "session2"
        assert rec.subject.id == "bob"

    def test_getitem(self, dummy_spiking_brainset):
        ds = Dataset(dummy_spiking_brainset)
        sample = ds[DatasetIndex("session1", 0.2, 0.4)]
        assert (sample.domain.end[-1] - sample.domain.start[0]) == 0.2

    def test_getitem_with_transform(self, dummy_spiking_brainset):
        def tf(data):
            data.subject.id = data.subject.id + "_transformed"
            return data

        # With transform as argument during init
        ds = Dataset(dummy_spiking_brainset, transform=tf)
        sample = ds[DatasetIndex("session1", 0.2, 0.4)]
        assert sample.subject.id == "alice_transformed"

        # With transform set later
        ds = Dataset(dummy_spiking_brainset)
        ds.transform = tf
        sample = ds[DatasetIndex("session1", 0.2, 0.4)]
        assert sample.subject.id == "alice_transformed"

    def test_get_sampling_intervals(self, dummy_spiking_brainset):
        ds = Dataset(dummy_spiking_brainset)
        samp_intervals = ds.get_sampling_intervals()
        expected = {
            "session1": Interval(0, 1.0),
            "session2": Interval(0, 1.5),
            "session3": Interval(0, 0.9),
            "session4": Interval(0, 2.0),
        }
        assert len(samp_intervals) == len(expected)
        for rid, expect in expected.items():
            actual = samp_intervals[rid]
            assert len(actual) == len(expect)
            assert (actual.start == expect.start).all()
            assert (actual.end == expect.end).all()

    def test_default_apply_namespace(self, dummy_spiking_brainset):
        # Test default namespacing
        ds = Dataset(dummy_spiking_brainset)
        sample = ds[DatasetIndex("session1", 0.2, 0.4, _namespace="test_space")]
        assert sample.session.id == "session1"
        assert sample.subject.id == "alice"

        # Test selectivity of namespace attributes
        ds = Dataset(dummy_spiking_brainset, namespace_attributes=["session.id"])
        sample = ds[DatasetIndex("session1", 0.2, 0.4, _namespace="test_space")]
        assert sample.session.id == "test_space/session1"
        assert sample.subject.id == "alice"

        # Test namespacing of unit ids
        ds = Dataset(
            dummy_spiking_brainset,
            namespace_attributes=["session.id", "subject.id", "units.id"],
        )
        sample = ds[DatasetIndex("session1", 0.2, 0.4, _namespace="test_space")]
        assert sample.session.id == "test_space/session1"
        assert sample.subject.id == "test_space/alice"
        for unit_id in sample.units.id:
            assert str(unit_id).startswith("test_space/")

        # Test error at incorrect attribute
        ds = Dataset(
            dummy_spiking_brainset,
            namespace_attributes=["session.id", "subject.id", "lfp.value"],
        )
        with pytest.raises(TypeError):
            sample = ds[DatasetIndex("session1", 0.2, 0.4, _namespace="test_space")]

        # Test error at non-existent attribute
        ds = Dataset(
            dummy_spiking_brainset,
            namespace_attributes=["session.id", "subject.id", "does.not.exist"],
        )
        with pytest.raises(AttributeError):
            sample = ds[DatasetIndex("session1", 0.2, 0.4, _namespace="test_space")]

    def test_repr(self, dummy_spiking_brainset):
        ds = Dataset(dummy_spiking_brainset)
        assert str(ds) == "Dataset(n_recordings=4)"

        class ChildDataset(Dataset): ...

        ds = ChildDataset(dummy_spiking_brainset)
        assert str(ds) == "ChildDataset(n_recordings=4)"

        class NoTransform:
            def __call__(self, data):
                return data

            def __repr__(self):
                return "<NoTransform>"

        ds = Dataset(dummy_spiking_brainset, transform=NoTransform())
        assert str(ds) == "Dataset(n_recordings=4, transform=<NoTransform>)"

    def test_illegal_recording_id(self, dummy_spiking_brainset):
        ds = Dataset(dummy_spiking_brainset)
        with pytest.raises(KeyError):
            ds.get_recording("illegal_recording_id")

    @pytest.mark.parametrize("keep_files_open", [True, False])
    def test_select_and_drop_recordings(self, dummy_spiking_brainset, keep_files_open):
        class ChildDataset(Dataset): ...

        ds = ChildDataset(dummy_spiking_brainset, keep_files_open=keep_files_open)
        val_rids = ["session3", "session1"]
        train_ds = ds.drop_recordings(val_rids)
        val_ds = ds.select_recordings(val_rids)

        assert train_ds.recording_ids == ["session2", "session4"]
        assert val_ds.recording_ids == ["session1", "session3"]
        for split_ds in (train_ds, val_ds):
            assert isinstance(split_ds, ChildDataset)
            assert list(split_ds.get_sampling_intervals()) == split_ds.recording_ids

        assert val_ds.get_recording("session1").session.id == "session1"
        with pytest.raises(KeyError):
            train_ds.get_recording("session1")

        # Original dataset is not modified
        assert ds.recording_ids == ["session1", "session2", "session3", "session4"]
        assert ds.get_recording("session1").session.id == "session1"

    def test_select_and_drop_recordings_series(self, dummy_spiking_brainset):
        # `in` on a Series checks its index, not its values
        ds = Dataset(dummy_spiking_brainset)
        rids = pd.Series(["session1", "session3"])
        assert ds.select_recordings(rids).recording_ids == ["session1", "session3"]
        assert ds.drop_recordings(rids).recording_ids == ["session2", "session4"]

    def test_select_and_drop_recordings_empty(self, dummy_spiking_brainset):
        ds = Dataset(dummy_spiking_brainset)
        for empty_ds in (
            ds.select_recordings([]),
            ds.drop_recordings(ds.recording_ids),
        ):
            assert empty_ds.recording_ids == []
            assert empty_ds.get_sampling_intervals() == {}

        assert ds.drop_recordings([]).recording_ids == ds.recording_ids

    def test_select_and_drop_recordings_unknown_id(self, dummy_spiking_brainset):
        ds = Dataset(dummy_spiking_brainset)
        with pytest.raises(ValueError, match="nonexistent"):
            ds.select_recordings(["session1", "nonexistent"])
        with pytest.raises(ValueError, match="nonexistent"):
            ds.drop_recordings(["session1", "nonexistent"])
        with pytest.raises(TypeError, match="not a str"):
            ds.drop_recordings("session1")


class TestNestedDataset:
    def test_init(self, dummy_spiking_brainset):
        # List based datasets that conflict in names
        ds1 = Dataset(dummy_spiking_brainset, recording_ids=["session1", "session2"])
        ds2 = Dataset(dummy_spiking_brainset, recording_ids=["session4", "session3"])
        with pytest.raises(ValueError, match="^Duplicate dataset class names found"):
            nested = NestedDataset([ds1, ds2])

        # List based datasets that don't conflict in names
        class ChildDataset(Dataset): ...

        ds2r = ChildDataset(
            dummy_spiking_brainset, recording_ids=["session4", "session3"]
        )
        nested = NestedDataset([ds1, ds2r])
        expected_rids = [
            "ChildDataset/session3",
            "ChildDataset/session4",
            "Dataset/session1",
            "Dataset/session2",
        ]
        assert nested.recording_ids == expected_rids

        # dict based datasets
        nested = NestedDataset({"ds1": ds1, "ds2": ds2})
        expected_rids = ["ds1/session1", "ds1/session2", "ds2/session3", "ds2/session4"]
        assert nested.recording_ids == expected_rids

        # test if input type other than expected:
        with pytest.raises(TypeError):
            NestedDataset(1)

    def test_init_with_empty_dataset(self, dummy_spiking_brainset):
        ds = Dataset(dummy_spiking_brainset, recording_ids=["session1"])
        empty_ds = Dataset(dummy_spiking_brainset, recording_ids=[])

        nested = NestedDataset({"ds": ds, "empty": empty_ds})
        assert nested.recording_ids == ["ds/session1"]
        assert list(nested.get_sampling_intervals()) == ["ds/session1"]

        assert NestedDataset({"empty": empty_ds}).recording_ids == []

    def test_select_and_drop_recordings(self, dummy_spiking_brainset):
        ds1 = Dataset(dummy_spiking_brainset, recording_ids=["session1", "session2"])
        ds2 = Dataset(dummy_spiking_brainset, recording_ids=["session2", "session3"])
        nested = NestedDataset({"ds1": ds1, "ds2": ds2})

        val_rids = ["ds2/session2", "ds1/session1"]
        train_ds = nested.drop_recordings(val_rids)
        val_ds = nested.select_recordings(val_rids)

        assert train_ds.recording_ids == ["ds1/session2", "ds2/session3"]
        assert val_ds.recording_ids == ["ds1/session1", "ds2/session2"]
        for split_ds in (train_ds, val_ds):
            assert isinstance(split_ds, NestedDataset)
            assert list(split_ds.get_sampling_intervals()) == split_ds.recording_ids
        assert val_ds.get_recording("ds2/session2").session.id == "session2"

        # Original dataset and its children are not modified
        assert nested.datasets == {"ds1": ds1, "ds2": ds2}
        assert len(nested.recording_ids) == 4
        assert ds1.recording_ids == ["session1", "session2"]
        assert ds2.recording_ids == ["session2", "session3"]

        # IDs without the dataset prefix are unknown
        with pytest.raises(ValueError, match="session1"):
            nested.drop_recordings(["session1"])

    def test_drop_recordings_removes_empty_children(self, dummy_spiking_brainset):
        ds1 = Dataset(dummy_spiking_brainset, recording_ids=["session1", "session2"])
        ds2 = Dataset(dummy_spiking_brainset, recording_ids=["session3"])
        nested = NestedDataset({"ds1": ds1, "ds2": ds2})

        dropped = nested.drop_recordings(["ds1/session1", "ds1/session2"])
        assert dropped.recording_ids == ["ds2/session3"]
        assert list(dropped.datasets) == ["ds2"]
        assert list(nested.datasets) == ["ds1", "ds2"]

    def test_select_and_drop_recordings_multi_level(self, dummy_spiking_brainset):
        ds = Dataset(dummy_spiking_brainset, recording_ids=["session1", "session2"])
        nested = NestedDataset({"outer": NestedDataset({"inner": ds}), "flat": ds})

        rids = ["outer/inner/session1", "flat/session2"]
        selected = nested.select_recordings(rids)
        dropped = nested.drop_recordings(rids)
        assert list(selected.get_sampling_intervals()) == [
            "outer/inner/session1",
            "flat/session2",
        ]
        assert list(dropped.get_sampling_intervals()) == [
            "outer/inner/session2",
            "flat/session1",
        ]


class TestSpikingDatasetMixin:
    def test_get_unit_ids(self, dummy_spiking_brainset):
        class SpikingDataset(SpikingDatasetMixin, Dataset): ...

        ds = SpikingDataset(dummy_spiking_brainset)
        expected_unit_ids = sorted(
            sum(
                [ds.get_recording(rid).units.id.tolist() for rid in ds.recording_ids],
                [],
            )
        )
        actual_unit_ids = ds.get_unit_ids()
        assert actual_unit_ids == expected_unit_ids


class TestMultiChannelDatasetMixin:
    def test_get_channel_ids_use_recording_view_ids(self, dummy_multichannel_brainset):
        class MultiChannelDatasetWithConstant(MultiChannelDatasetMixin, Dataset): ...

        ds = MultiChannelDatasetWithConstant(dummy_multichannel_brainset)

        all_ids = ds.get_channel_ids()
        assert all_ids == [
            "alice/ch0",
            "alice/ch1",
            "alice/ch2",
            "bob/ch0",
            "bob/ch1",
            "bob/ch2",
        ]

    def test_get_channel_ids_match_hook_uniquified_recording_ids(
        self, dummy_multichannel_brainset
    ):
        class MultiChannelDatasetWithConstantUniquify(
            MultiChannelDatasetMixin, Dataset
        ):
            multichannel_dataset_mixin_uniquify_channel_ids_with_subject = True
            multichannel_dataset_mixin_uniquify_channel_ids_with_session = True

        ds = MultiChannelDatasetWithConstantUniquify(dummy_multichannel_brainset)

        recording_ids = ds.get_recording("session1").channels.id.tolist()
        assert recording_ids == [
            "alice/session1/ch0",
            "alice/session1/ch1",
            "alice/session1/ch2",
        ]

        all_ids = ds.get_channel_ids()
        assert all_ids == [
            "alice/session1/ch0",
            "alice/session1/ch1",
            "alice/session1/ch2",
            "bob/session2/ch0",
            "bob/session2/ch1",
            "bob/session2/ch2",
        ]

    def test_get_channel_ids_match_hook_uniquified_subject_only_ids(
        self, dummy_multichannel_brainset
    ):
        class MultiChannelDatasetWithConstantUniquifySubjectOnly(
            MultiChannelDatasetMixin, Dataset
        ):
            multichannel_dataset_mixin_uniquify_channel_ids_with_subject = True
            multichannel_dataset_mixin_uniquify_channel_ids_with_session = False

        ds = MultiChannelDatasetWithConstantUniquifySubjectOnly(
            dummy_multichannel_brainset
        )

        recording_ids = ds.get_recording("session1").channels.id.tolist()
        assert recording_ids == [
            "alice/ch0",
            "alice/ch1",
            "alice/ch2",
        ]

        all_ids = ds.get_channel_ids()
        assert all_ids == [
            "alice/ch0",
            "alice/ch1",
            "alice/ch2",
            "bob/ch0",
            "bob/ch1",
            "bob/ch2",
        ]

    def test_get_recording_hook_default_subject_only_uniquify(
        self, dummy_multichannel_brainset
    ):
        class MultiChannelDatasetWithConstant(MultiChannelDatasetMixin, Dataset): ...

        ds = MultiChannelDatasetWithConstant(dummy_multichannel_brainset)
        rec = ds.get_recording("session1")

        assert rec.channels.id.tolist() == [
            "alice/ch0",
            "alice/ch1",
            "alice/ch2",
        ]

    def test_build_channel_prefix_raises_when_subject_metadata_missing(
        self, dummy_multichannel_brainset
    ):
        class MultiChannelDatasetWithConstant(MultiChannelDatasetMixin, Dataset): ...

        ds = MultiChannelDatasetWithConstant(dummy_multichannel_brainset)
        ds.multichannel_dataset_mixin_uniquify_channel_ids_with_subject = True
        ds.multichannel_dataset_mixin_uniquify_channel_ids_with_session = False

        class _MissingSubjectData:
            session = type("Session", (), {"id": "session1"})()

        with pytest.raises(AttributeError):
            ds._build_multichannel_channel_id_prefix(_MissingSubjectData())
