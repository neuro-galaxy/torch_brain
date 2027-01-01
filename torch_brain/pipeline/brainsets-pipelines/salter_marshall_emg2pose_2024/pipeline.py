# /// brainset-pipeline
# python-version = "3.11"
# dependencies = [
#   "boto3~=1.41.0",
# ]
# ///
"""emg2pose (Salter et al., NeurIPS 2024 Datasets & Benchmarks): 16-channel wrist sEMG
with motion-capture hand joint angles, 193 participants, 29 stages.

The data is released by Meta under CC BY-NC-SA 4.0 (non-commercial, share-alike), see
https://github.com/facebookresearch/emg2pose. This license also covers the processed files.
"""

import datetime
import io
import tarfile
from argparse import ArgumentParser
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from torch_brain.data import (
    ArrayDict,
    BrainsetDescription,
    Data,
    DeviceDescription,
    Interval,
    RegularTimeSeries,
    SessionDescription,
    SubjectDescription,
)
from torch_brain.pipeline import BrainsetPipeline
from torch_brain.utils.s3 import get_cached_s3_client

parser = ArgumentParser()
parser.add_argument("--redownload", action="store_true")
parser.add_argument("--reprocess", action="store_true")
parser.add_argument(
    "--mini",
    action="store_true",
    help="Only prepare the official sample: 30 recordings of one session (0.6 GB raw)",
)

SAMPLING_RATE = 2000.0  # Hz
NUM_CHANNELS = 16

# Columns of `joint_angles`, in order. FE: flexion/extension, AA: abduction/adduction.
JOINT_IDS = [
    *("thumb_cmc_fe", "thumb_cmc_aa", "thumb_mcp_fe", "thumb_ip_fe"),
    *(
        f"{finger}_{joint}"
        for finger in ("index", "middle", "ring", "pinky")
        for joint in ("mcp_aa", "mcp_fe", "pip_fe", "dip_fe")
    ),
]


class Pipeline(BrainsetPipeline):
    brainset_id = "salter_marshall_emg2pose_2024"
    bucket = "fb-ctrl-oss"
    prefix = "emg2pose"
    parser = parser

    @classmethod
    def get_manifest(cls, raw_dir: Path, args) -> pd.DataFrame:
        archive = "emg2pose_dataset_mini.tar" if args.mini else "emg2pose_dataset.tar"
        # TODO: indexing the full archive takes ~45 min, since the 25k headers can only
        # be found one after the other. It is only done once, but could be made faster.
        index_path = raw_dir / f"{archive}.index.csv"
        if index_path.exists() and not args.redownload:
            return pd.read_csv(index_path, index_col="id")

        manifest = index_archive(cls.bucket, f"{cls.prefix}/{archive}")
        raw_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = index_path.with_suffix(".tmp")
        manifest.to_csv(tmp_path)
        tmp_path.replace(index_path)
        return manifest

    def download(self, manifest_item) -> Path:
        self.update_status("DOWNLOADING")
        fpath = self.raw_dir / f"{manifest_item.Index}.hdf5"
        if fpath.exists() and not self.args.redownload:
            return fpath

        content = read_range(
            self.bucket,
            manifest_item.key,
            manifest_item.offset,
            manifest_item.num_bytes,
            etag=manifest_item.etag,
        )
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = fpath.with_suffix(".tmp")
        tmp_path.write_bytes(content)
        tmp_path.replace(fpath)
        return fpath

    def process(self, fpath: Path) -> None:
        recording_id = fpath.stem
        store_path = self.processed_dir / f"{recording_id}.h5"
        if store_path.exists() and not self.args.reprocess:
            self.update_status("Skipped Processing")
            return

        self.update_status("Loading HDF5")
        with h5py.File(fpath, "r") as f:
            group = f["emg2pose"]
            attrs = dict(group.attrs)
            timeseries = group["timeseries"][:]
        check_format(attrs, timeseries)
        side = attrs["side"]

        brainset_description = BrainsetDescription(
            id=self.brainset_id,
            origin_version="2024-06-12",  # upload date, the release has no version number
            derived_version="1.0.0",
            source="https://github.com/facebookresearch/emg2pose",
            description="emg2pose: 2 kHz, 16-channel surface EMG from a wristband, with "
            "hand joint angles from motion capture. Each recording is one hand during one "
            "stage (a set of prompted movements).",
            license="CC-BY-NC-SA-4.0",
        )
        subject = SubjectDescription(id=attrs["user"], species="HOMO_SAPIENS")
        session = SessionDescription(
            id=recording_id,
            recording_date=datetime.datetime.fromtimestamp(
                attrs["start"], tz=datetime.timezone.utc
            ).replace(tzinfo=None),
            # The original "session": all stages recorded with one placement of the bands
            band_placement_id=attrs["session"],
            # Unix time of t=0, to align the two hands
            start_timestamp=float(timeseries["time"][0]),
            stage=attrs["stage"],
            side=side,
            moving_hand=attrs["moving_hand"],
        )
        device = DeviceDescription(id=f"semg_rd_{side}", recording_tech="SURFACE_EMG")

        self.update_status("Extracting EMG and Joint Angles")
        grid_index = snap_to_grid(timeseries["time"], SAMPLING_RATE)
        emg = to_regular(grid_index, signal=timeseries["emg"])
        pose = to_regular(grid_index, joint_angles=timeseries["joint_angles"])

        channels = ArrayDict(
            # The side is in the id since both hands of a subject share the electrode numbers
            id=np.array([f"{side}_emg_{i:02d}" for i in range(NUM_CHANNELS)]),
            type=np.array(["EMG"] * NUM_CHANNELS),
            electrode_index=np.arange(NUM_CHANNELS),
        )
        joints = ArrayDict(id=np.array(JOINT_IDS))

        # Official split. These differ between the two hands of some recordings.
        split = {"val": "valid"}.get(attrs["split"], attrs["split"])
        splits = Data(
            assignment=split,
            generalization=attrs["generalization"],
            held_out_user=bool(attrs["held_out_user"]),
            held_out_stage=bool(attrs["held_out_stage"]),
        )

        data = Data(
            brainset=brainset_description,
            subject=subject,
            session=session,
            device=device,
            emg=emg,
            channels=channels,
            pose=pose,
            joints=joints,
            pose_valid_intervals=find_valid_pose(pose),
            splits=splits,
            domain=emg.domain,
        )

        self.update_status("Storing")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        data.save(store_path)


class RemoteFile(io.RawIOBase):
    r"""Read-only, seekable view of an S3 object. Each read is one range request."""

    def __init__(self, bucket: str, key: str):
        head = get_cached_s3_client().head_object(Bucket=bucket, Key=key)
        self.bucket, self.key = bucket, key
        self.size, self.etag = head["ContentLength"], head["ETag"]
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}[whence]
        self._pos = base + offset
        return self._pos

    def readinto(self, buffer) -> int:
        size = min(len(buffer), self.size - self._pos)
        if size <= 0:
            return 0
        buffer[:size] = read_range(
            self.bucket, self.key, self._pos, size, etag=self.etag
        )
        self._pos += size
        return size


def read_range(bucket: str, key: str, offset: int, size: int, etag: str) -> bytes:
    r"""Read part of an S3 object. Fails if the object is not the ``etag`` version."""
    response = get_cached_s3_client().get_object(
        Bucket=bucket,
        Key=key,
        Range=f"bytes={offset}-{offset + size - 1}",
        IfMatch=etag,
    )
    content = response["Body"].read()
    if len(content) != size:
        raise RuntimeError(f"Expected {size} bytes from {key}, got {len(content)}")
    return content


def index_archive(bucket: str, key: str) -> pd.DataFrame:
    r"""Locate the recordings inside a remote (uncompressed) tar, by only reading the tar
    headers. This way, recordings can be downloaded one by one, and there is no need to
    store the 431 GiB archive."""
    remote = RemoteFile(bucket, key)
    rows = []
    buffered = io.BufferedReader(remote, buffer_size=2048)
    with tarfile.open(fileobj=buffered, mode="r:") as tar:
        for member in tar:
            path = Path(member.name)
            if not member.isfile() or path.suffix != ".hdf5":
                continue
            rows.append(
                {
                    "id": path.stem,
                    "key": key,
                    "offset": member.offset_data,
                    # not "size", since `manifest_item.size` is the length of the row
                    # when a single recording is prepared (it is then a pd.Series)
                    "num_bytes": member.size,
                    "etag": remote.etag,
                }
            )
            if len(rows) % 1000 == 0:
                print(f"Indexed {len(rows)} recordings of {key}")
    return pd.DataFrame(rows).set_index("id")


def check_format(attrs: dict, timeseries: np.ndarray) -> None:
    expected_shapes = {
        "time": (),
        "emg": (NUM_CHANNELS,),
        "joint_angles": (len(JOINT_IDS),),
    }
    for name, expected in expected_shapes.items():
        shape = timeseries.dtype[name].shape
        if shape != expected:
            raise ValueError(f"Expected {name} to have shape {expected}, got {shape}")
    if attrs["sample_rate"] != SAMPLING_RATE:
        raise ValueError(f"Unexpected sampling rate: {attrs['sample_rate']}")


def snap_to_grid(timestamps: np.ndarray, sampling_rate: float) -> np.ndarray:
    r"""Position of each sample on a regular grid that starts at the first sample.

    Consecutive timestamps are 0.9 to 1.1 samples apart, except where samples are missing
    (gaps of 8 samples or more in the files we checked). Rounding each step keeps the gaps
    and ignores the small variations. These can add up, so the result can be ~0.1 s away
    from the original timestamps at the end of a recording.
    """
    steps = np.round(np.diff(timestamps) * sampling_rate).astype(np.int64)
    if (steps < 1).any():
        raise ValueError("timestamps are duplicated or not sorted")
    return np.concatenate([[0], np.cumsum(steps)])


def to_regular(grid_index: np.ndarray, **arrays: np.ndarray) -> RegularTimeSeries:
    r"""Time series starting at 0, with NaNs where samples are missing."""
    return RegularTimeSeries.from_gappy_timeseries(
        timestamps=grid_index / SAMPLING_RATE,
        sampling_rate=SAMPLING_RATE,
        gap_value=np.nan,
        **arrays,
    )


def find_valid_pose(pose: RegularTimeSeries) -> Interval:
    r"""Intervals with usable joint angles. When the inverse kinematics solver fails, all
    joint angles are zero (up to 1e-8, like in the official code).

    TODO: in the raw files, the angles ramp linearly to and from zero for ~1/60 s around
    each failure (probably from the interpolation from 60 Hz to 2 kHz). The official code
    counts these ramps as valid, and so do we for now.
    """
    # NaNs (missing samples) compare as False
    valid = np.abs(pose.joint_angles).max(axis=1) > 1e-8
    edges = np.diff(valid.astype(np.int8), prepend=0, append=0)
    return Interval(
        start=np.flatnonzero(edges == 1) / pose.sampling_rate,
        end=np.flatnonzero(edges == -1) / pose.sampling_rate,
    )
