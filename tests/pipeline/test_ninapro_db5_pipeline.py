import hashlib
import io
import zipfile
from argparse import Namespace

import numpy as np
import pytest
from _utils import add_pipelines_to_path
from scipy.io import savemat

from torch_brain.datasets import PizzolatoAtzoriNinapro2017

add_pipelines_to_path()
from pizzolato_atzori_ninapro_db5_2017 import (  # noqa: E402  # ty:ignore[unresolved-import]
    pipeline as db5,
)

ARGS = Namespace(redownload=False, reprocess=False)
REST, MOVE = 10, 20  # samples


def _make_mat(num_movements, delay=0):
    """Synthetic file with the same layout as the official ones. ``delay`` is the
    reaction time, by which the corrected labels are shifted."""
    label, repetition = [], []
    for m in range(1, num_movements + 1):
        for r in range(1, 7):
            label += [0] * REST + [m] * MOVE
            repetition += [r] * (REST + MOVE)
    label = np.array(label + [0] * REST, dtype=np.int8)
    repetition = np.array(repetition + [0] * REST, dtype=np.int8)
    n = len(label)
    rng = np.random.default_rng(0)
    return {
        "emg": rng.integers(-128, 128, (n, 16)).astype(np.float32),
        "acc": rng.normal(size=(n, 3)).astype(np.float32),
        "glove": rng.normal(size=(n, 22)).astype(np.float32),
        "stimulus": label[:, None],
        "repetition": repetition[:, None],
        "restimulus": np.roll(label, delay)[:, None],
        "rerepetition": np.roll(repetition, delay)[:, None],
        # wrong on purpose, as in the official files
        "subject": 11,
        "exercise": 3,
        "frequency": 200,
        "age": 28,
        "gender": "f",
        "height": 170,
        "weight": 65,
        "laterality": "r",
        "circumference": 23.5,
    }


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("ninapro")
    mats = {}
    with zipfile.ZipFile(root / "s2.zip", "w") as archive:
        for exercise, num_movements in db5.NUM_MOVEMENTS.items():
            mats[exercise] = _make_mat(num_movements, delay=3)
            buffer = io.BytesIO()
            savemat(buffer, mats[exercise])
            archive.writestr(f"s2/S2_E{exercise}_A1.mat", buffer.getvalue())
    pipeline = db5.Pipeline(
        raw_dir=root, processed_dir=root / db5.Pipeline.brainset_id, args=ARGS
    )
    pipeline.processed_dir.mkdir()
    pipeline.process(root / "s2.zip")
    return PizzolatoAtzoriNinapro2017(root=str(root)), mats


def test_recordings(processed):
    ds, mats = processed
    assert ds.recording_ids == ["s02_e1", "s02_e2", "s02_e3"]
    assert len(set(ds.get_channel_ids())) == 16

    all_movements = []
    for exercise, mat in mats.items():
        data = ds.get_recording(f"s02_e{exercise}")
        assert data.subject.id == "s02"
        assert data.session.exercise == exercise
        np.testing.assert_array_equal(data.emg.signal, mat["emg"])
        np.testing.assert_array_equal(data.accelerometer.acc, mat["acc"])
        np.testing.assert_array_equal(data.glove.sensors, mat["glove"])

        assert len(data.movements) == 6 * db5.NUM_MOVEMENTS[exercise]
        np.testing.assert_allclose(data.prompts.start[0], REST / 200)
        np.testing.assert_allclose(data.movements.start[0], (REST + 3) / 200)
        np.testing.assert_allclose(data.movements.end[0], (REST + MOVE + 3) / 200)
        all_movements.append(np.unique(data.movements.movement))
    np.testing.assert_array_equal(np.concatenate(all_movements), np.arange(1, 53))


def test_splits(processed):
    ds, _ = processed
    movements = ds.get_recording("s02_e1").movements
    for split, repetitions in {
        "train": [1, 3, 4, 6],
        "valid": [2],
        "test": [5],
    }.items():
        intervals = ds.get_sampling_intervals(split)["s02_e1"]
        index = np.searchsorted(movements.start, intervals.start)
        assert np.unique(movements.repetition[index]).tolist() == repetitions
        assert len(intervals) == 12 * len(repetitions)
    with pytest.raises(ValueError, match="Invalid split"):
        ds.get_sampling_intervals("val")


def test_missing_repetition():
    label = np.repeat([0, 1, 0, 2], 5)
    with pytest.raises(ValueError, match="Unexpected movements"):
        db5.extract_movements(label, np.ones(20), exercise=1)


def test_parse_filename():
    assert db5.parse_filename("s10/S10_E3_A1.mat") == (10, 3)
    with pytest.raises(ValueError, match="Unexpected file name"):
        db5.parse_filename("s10/S10_E4_A1.mat")


def test_download(tmp_path, monkeypatch):
    item = db5.Pipeline.get_manifest(tmp_path, ARGS).loc["s1"]
    item.Index = "s1"
    pipeline = db5.Pipeline(raw_dir=tmp_path, processed_dir=tmp_path, args=ARGS)
    monkeypatch.setattr(
        db5.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"data")
    )
    with pytest.raises(ValueError, match="Wrong checksum"):
        pipeline.download(item)
    assert not list(tmp_path.iterdir())

    item.md5 = hashlib.md5(b"data").hexdigest()
    assert pipeline.download(item).read_bytes() == b"data"
