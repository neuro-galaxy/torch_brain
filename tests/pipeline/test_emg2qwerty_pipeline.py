import io
import json
import tarfile
from argparse import Namespace

import h5py
import numpy as np
import pytest
from _utils import add_pipelines_to_path

from torch_brain.data import Data
from torch_brain.datasets import SivakumarMandelEmg2Qwerty2024

add_pipelines_to_path()
from sivakumar_mandel_emg2qwerty_2024 import (  # noqa: E402  # ty:ignore[unresolved-import]
    pipeline as emg2qwerty,
)

SESSIONS = [f"2020-08-13-159735428{i}-keystrokes" for i in range(3)]
N_SAMPLES = 8000  # 4 s at 2 kHz
T0 = 1597354281.0
# The clock drifts by 10 ms over the recording, so timestamps are not on a 2 kHz grid
DT = (4.0 + 0.01) / N_SAMPLES
UNIX_TIMES = T0 + np.arange(N_SAMPLES) * DT


def _unix(sample):
    return T0 + sample * DT


def _key(key, press, release):
    return {"key": key, "ascii": 0, "start": _unix(press), "end": _unix(release)}


# In samples. "a" and "b" overlap, "x" is typed during setup.
KEYSTROKES = [
    _key("x", 500, 600),
    _key("a", 2000, 2300),
    _key("b", 2200, 2500),
    _key("Key.enter", 3000, 3100),
    _key("c", 7000, 8100),  # released after the last sample
]


def _prompt(name, start, end, payload=None):
    return {
        "name": name,
        "start": _unix(start),
        "end": _unix(end),
        "payload": payload,
        "payload_type": None if payload is None else "text_prompt",
    }


PROMPTS = [
    _prompt("Metadata", 400, 1000),
    _prompt("text_prompt", 1000, 3500, {"prompt_num": 0, "text": "ab⏎"}),
    _prompt("text_prompt", 3500, 7800, {"prompt_num": 1, "text": "c⏎"}),
]


def _write_session(path, session, unix_times=UNIX_TIMES):
    dtype = [("emg_right", "<f4", 16), ("time", "<f8"), ("emg_left", "<f4", 16)]
    timeseries = np.zeros(len(unix_times), dtype=dtype)
    timeseries["time"] = unix_times
    timeseries["emg_left"] = np.arange(16)
    timeseries["emg_right"] = 100 + np.arange(16)
    with h5py.File(path, "w") as file:
        group = file.create_group("emg2qwerty")
        group.create_dataset("timeseries", data=timeseries)
        group.attrs["session_name"] = session
        group.attrs["user"] = "09456349"
        group.attrs["condition"] = "on_keyboard"
        group.attrs["daq_sample_rate"] = "2000.0"
        group.attrs["keystrokes"] = json.dumps(KEYSTROKES)
        group.attrs["prompts"] = json.dumps(PROMPTS)
        group.attrs["quality_check_tags"] = np.array([])


def _write_splits(splits_dir):
    def entries(*sessions):
        return [{"user": 9456349, "session": s} for s in sessions]

    splits_dir.mkdir(parents=True)
    empty = {"train": [], "val": [], "test": []}
    for i in range(8):
        dataset = {**empty, "test": entries(SESSIONS[2])} if i == 0 else empty
        (splits_dir / f"user{i}.yaml").write_text(json.dumps({"dataset": dataset}))
    dataset = {
        "train": entries(SESSIONS[0]),
        "val": entries(SESSIONS[1]),
        "test": entries(SESSIONS[2]),
    }
    (splits_dir / "generic.yaml").write_text(json.dumps({"dataset": dataset}))


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("Tests should not download anything")

    monkeypatch.setattr(emg2qwerty.urllib.request, "urlopen", no_network)

    raw_dir = tmp_path / "raw"
    sessions_dir = raw_dir / emg2qwerty.ARCHIVE_NAME
    sessions_dir.mkdir(parents=True)
    for session in SESSIONS:
        _write_session(sessions_dir / f"{session}.hdf5", session)
    _write_splits(raw_dir / "splits")
    return raw_dir


@pytest.fixture
def processed_root(raw_dir, tmp_path):
    root = tmp_path / "processed"
    processed_dir = root / emg2qwerty.Pipeline.brainset_id
    processed_dir.mkdir(parents=True)
    args = Namespace(redownload=False, reprocess=False, max_sessions=len(SESSIONS))
    manifest = emg2qwerty.Pipeline.get_manifest(raw_dir, args)
    pipeline = emg2qwerty.Pipeline(raw_dir, processed_dir, args)
    for item in manifest.itertuples():
        pipeline._run_item(item)
    return root


@pytest.fixture
def data(processed_root):
    path = processed_root / emg2qwerty.Pipeline.brainset_id / f"{SESSIONS[0]}.h5"
    with h5py.File(path, "r") as file:
        yield Data.from_hdf5(file, lazy=False)


def test_emg_and_channels(data):
    assert data.emg.signal.shape == (N_SAMPLES, 32)
    assert data.emg.signal.dtype == np.float32
    assert data.emg.sampling_rate == 2000
    assert data.domain.start[0] == 0
    # left before right, even though the source file has them the other way around
    np.testing.assert_array_equal(
        data.emg.signal[0, [0, 15, 16, 31]], [0, 15, 100, 115]
    )
    assert data.channels.id[[0, 15, 16, 31]].tolist() == [
        "left_00",
        "left_15",
        "right_00",
        "right_15",
    ]


def test_keystrokes_align_with_samples_despite_clock_drift(data):
    np.testing.assert_allclose(
        data.keystrokes.timestamps * 2000, [2000, 2200, 3000, 7000], atol=1e-2
    )


def test_keystrokes_may_overlap_and_exclude_setup(data):
    assert data.keystrokes.key.tolist() == ["a", "b", "Key.enter", "c"]
    assert data.keystrokes.release[0] > data.keystrokes.timestamps[1]
    # release times follow the origin when slicing
    sliced = data.slice(0.9, 1.05).keystrokes
    assert sliced.key.tolist() == ["a"]
    np.testing.assert_allclose(sliced.release, [2300 / 2000 - 0.9], atol=1e-4)


def test_release_after_last_sample_is_not_clipped(data):
    assert data.keystrokes.release[-1] > data.domain.end[-1]


def test_prompts(data):
    assert data.prompts.text.tolist() == ["ab\n", "c\n"]
    np.testing.assert_allclose(data.prompts.start, [0.5, 1.75], atol=1e-4)


def test_subject_id_keeps_leading_zero(data):
    assert data.subject.id == "09456349"


def test_gap_in_timestamps_raises():
    unix_times = UNIX_TIMES.copy()
    unix_times[100:] += 0.1
    with pytest.raises(ValueError, match="gap"):
        emg2qwerty.check_timestamps(unix_times)


def test_max_sessions_limits_manifest(raw_dir):
    args = Namespace(redownload=False, reprocess=False, max_sessions=2)
    manifest = emg2qwerty.Pipeline.get_manifest(raw_dir, args)
    assert manifest.index.tolist() == SESSIONS[:2]


def _archive():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in ["../a.hdf5", "x/readme.txt", "x/b.hdf5", "x/c.hdf5"]:
            info = tarfile.TarInfo(name)
            info.size = 4
            archive.addfile(info, io.BytesIO(b"data"))
    buffer.seek(0)
    return buffer


def test_extract_sessions_stops_early_and_stays_in_directory(tmp_path):
    sessions_dir = tmp_path / "sessions"
    emg2qwerty.extract_sessions(_archive(), sessions_dir, max_sessions=2)
    assert sorted(p.name for p in sessions_dir.iterdir()) == ["a.hdf5", "b.hdf5"]
    assert list(tmp_path.iterdir()) == [sessions_dir]


def test_extract_sessions_keeps_existing_files(tmp_path):
    (tmp_path / "b.hdf5").write_bytes(b"old")
    emg2qwerty.extract_sessions(_archive(), tmp_path, max_sessions=3)
    assert (tmp_path / "b.hdf5").read_bytes() == b"old"
    emg2qwerty.extract_sessions(_archive(), tmp_path, max_sessions=3, overwrite=True)
    assert (tmp_path / "b.hdf5").read_bytes() == b"data"


@pytest.mark.parametrize(
    "split_type, split, expected",
    [
        ("generic", "train", [SESSIONS[0]]),
        ("generic", "valid", [SESSIONS[1]]),
        ("generic", "test", [SESSIONS[2]]),
        ("personalized", "train", []),
        ("personalized", "test", [SESSIONS[2]]),
    ],
)
def test_dataset_splits(processed_root, split_type, split, expected):
    dataset = SivakumarMandelEmg2Qwerty2024(processed_root, split_type=split_type)
    intervals = dataset.get_sampling_intervals(split)
    assert list(intervals) == expected
    for interval in intervals.values():
        np.testing.assert_allclose(interval.start, [0.5], atol=1e-4)
        np.testing.assert_allclose(interval.end, [3.9], atol=1e-4)


def test_dataset_without_split(processed_root):
    dataset = SivakumarMandelEmg2Qwerty2024(processed_root)
    assert sorted(dataset.get_sampling_intervals()) == SESSIONS
    assert len(dataset.get_channel_ids()) == 32 * len(SESSIONS)
    assert dataset.get_channel_ids()[0] == "09456349/left_00"


def test_dataset_invalid_arguments(processed_root):
    with pytest.raises(ValueError, match="split_type"):
        SivakumarMandelEmg2Qwerty2024(processed_root, split_type="invalid")
    dataset = SivakumarMandelEmg2Qwerty2024(processed_root)
    with pytest.raises(ValueError, match="split"):
        dataset.get_sampling_intervals("invalid")
