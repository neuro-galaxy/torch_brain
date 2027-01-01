import io
import tarfile
from argparse import Namespace

import h5py
import numpy as np
import pytest
from _utils import add_pipelines_to_path

from torch_brain.data import Data
from torch_brain.datasets import SalterMarshallEmg2pose2024

add_pipelines_to_path()
from salter_marshall_emg2pose_2024 import (  # noqa: E402  # ty:ignore[unresolved-import]
    pipeline as emg2pose,
)

FS = 2000
START = 1670313403.0
N = 1000
GAP_START, GAP_SIZE = 600, 40  # 40 missing samples before row 600
IK_FAILURE = slice(200, 300)

# recording id -> side, split, generalization
RECORDINGS = {
    "session-a-recording-1_left": ("left", "train", "none"),
    "session-a-recording-1_right": ("right", "test", "stage"),
    "session-b-recording-1_left": ("left", "val", "user"),
}


def _make_raw(path, side, split, generalization):
    """Synthetic file with the same layout as the official ones."""
    dtype = [("time", "<f8"), ("joint_angles", "<f4", (20,)), ("emg", "<f4", (16,))]
    rng = np.random.default_rng(0)
    x = np.zeros(N, dtype=dtype)
    position = np.arange(N) + GAP_SIZE * (np.arange(N) >= GAP_START)
    x["time"] = START + (position + rng.uniform(-0.05, 0.05, N)) / FS
    x["emg"] = rng.standard_normal((N, 16))
    x["joint_angles"] = rng.uniform(0.1, 1.0, (N, 20))
    x["joint_angles"][IK_FAILURE] = 0
    with h5py.File(path, "w") as f:
        group = f.create_group("emg2pose")
        group.create_dataset("timeseries", data=x)
        group.attrs.update(
            {
                "session": path.stem.split("-recording")[0],
                "user": "29ddab35d7",
                "stage": "FingerFreeform",
                "side": side,
                "moving_hand": "both",
                "start": START,
                "end": START + N / FS,
                "sample_rate": float(FS),
                "num_channels": 16,
                "filename": path.stem,
                "split": split,
                "generalization": generalization,
                "held_out_user": "user" in generalization,
                "held_out_stage": "stage" in generalization,
            }
        )
    return x


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("emg2pose")
    raw_dir = root / "raw"
    processed_dir = root / "processed" / "salter_marshall_emg2pose_2024"
    raw_dir.mkdir()
    pipeline = emg2pose.Pipeline(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        args=Namespace(redownload=False, reprocess=False, mini=False),
    )
    raw = {}
    for rid, metadata in RECORDINGS.items():
        fpath = raw_dir / f"{rid}.hdf5"
        raw[rid] = _make_raw(fpath, *metadata)
        pipeline.process(fpath)
    return root / "processed", raw


def test_recording(processed):
    root, raw = processed
    rid = "session-a-recording-1_left"
    path = root / "salter_marshall_emg2pose_2024" / f"{rid}.h5"
    with h5py.File(path) as f:
        data = Data.from_hdf5(f, lazy=False)

    assert data.session.id == rid
    assert data.session.band_placement_id == "session-a"
    assert data.subject.id == "29ddab35d7"
    assert len(data.channels) == 16
    assert len(set(data.joints.id)) == 20

    # samples are at the right place, on both sides of the gap
    x = raw[rid]
    gap = slice(GAP_START, GAP_START + GAP_SIZE)
    assert data.emg.signal.shape == (N + GAP_SIZE, 16)
    assert data.pose.joint_angles.shape == (N + GAP_SIZE, 20)
    np.testing.assert_array_equal(data.emg.signal[:GAP_START], x["emg"][:GAP_START])
    np.testing.assert_array_equal(data.emg.signal[gap.stop :], x["emg"][GAP_START:])
    assert np.isnan(data.emg.signal[gap]).all()
    assert np.isnan(data.pose.joint_angles[gap]).all()

    np.testing.assert_allclose(data.domain.start, [0, gap.stop / FS])
    np.testing.assert_allclose(data.domain.end, [gap.start / FS, (N + GAP_SIZE) / FS])
    # neither the solver failure nor the gap are valid
    np.testing.assert_allclose(
        data.pose_valid_intervals.start * FS, [0, IK_FAILURE.stop, gap.stop]
    )
    np.testing.assert_allclose(
        data.pose_valid_intervals.end * FS, [IK_FAILURE.start, gap.start, N + GAP_SIZE]
    )


def test_dataset(processed):
    root, _ = processed
    ds = SalterMarshallEmg2pose2024(root=str(root))
    left, right, other = sorted(RECORDINGS)
    assert ds.recording_ids == [left, right, other]

    assert set(ds.get_sampling_intervals()) == set(RECORDINGS)
    assert set(ds.get_sampling_intervals(split="train")) == {left}
    assert set(ds.get_sampling_intervals(split="valid")) == {other}
    assert set(ds.get_sampling_intervals(split="test")) == {right}
    assert set(ds.get_sampling_intervals(generalization="stage")) == {right}
    with pytest.raises(ValueError, match="Invalid split"):
        ds.get_sampling_intervals(split="val")
    with pytest.raises(ValueError, match="Invalid generalization"):
        ds.get_sampling_intervals(generalization="none")

    assert len(ds.get_sampling_intervals()[left]) == 3
    assert len(ds.get_sampling_intervals(skip_invalid_pose=False)[left]) == 2

    # same subject: 16 channels per hand
    assert len(set(ds.get_channel_ids())) == 32


def test_snap_to_grid():
    # small steps that add up to a drift are ignored, but gaps are kept
    steps = np.r_[np.full(1000, 0.9), 9, np.full(1000, 1.1)]
    timestamps = START + np.r_[0, np.cumsum(steps)] / FS
    index = emg2pose.snap_to_grid(timestamps, FS)
    np.testing.assert_array_equal(
        np.diff(index), np.r_[np.ones(1000), 9, np.ones(1000)]
    )
    with pytest.raises(ValueError, match="not sorted"):
        emg2pose.snap_to_grid(timestamps[::-1], FS)


def test_download_from_archive(tmp_path, monkeypatch):
    contents = {f"rec-{i}_left": bytes([i]) * (3000 * i + 7) for i in range(1, 4)}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, content in {**contents, "metadata": b"a,b"}.items():
            suffix = ".csv" if name == "metadata" else ".hdf5"
            info = tarfile.TarInfo(f"emg2pose_data/{name}{suffix}")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    archive = buffer.getvalue()

    class FakeS3:
        def head_object(self, Bucket, Key):
            return {"ContentLength": len(archive), "ETag": "v1"}

        def get_object(self, Bucket, Key, Range, IfMatch):
            assert IfMatch == "v1"
            start, end = map(int, Range.removeprefix("bytes=").split("-"))
            return {"Body": io.BytesIO(archive[start : end + 1])}

    monkeypatch.setattr(emg2pose, "get_cached_s3_client", FakeS3)
    args = Namespace(redownload=False, reprocess=False, mini=True)
    manifest = emg2pose.Pipeline.get_manifest(tmp_path, args)
    assert list(manifest.index) == list(contents)

    # the second call reads the cached index
    monkeypatch.setattr(emg2pose, "index_archive", None)
    manifest = emg2pose.Pipeline.get_manifest(tmp_path, args)

    pipeline = emg2pose.Pipeline(tmp_path, tmp_path / "processed", args)
    for rid in contents:
        # same as the runner with `--single`
        item = manifest.loc[rid]
        item.Index = rid
        assert pipeline.download(item).read_bytes() == contents[rid]
