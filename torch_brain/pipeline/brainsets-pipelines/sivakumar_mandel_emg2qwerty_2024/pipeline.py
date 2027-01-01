# /// brainset-pipeline
# python-version = "3.11"
# dependencies = []
# ///
"""emg2qwerty (Sivakumar et al., NeurIPS 2024 Datasets & Benchmarks): surface EMG from
both wrists of 108 participants while they type prompted text on a QWERTY keyboard.

Source: https://github.com/facebookresearch/emg2qwerty

The dataset is licensed under CC BY-NC-SA 4.0, and so are the processed files that this
pipeline creates: non-commercial use only, with attribution, and shared under the same
license.

All 1135 sessions are in one 308 GB ``.tar.gz``, and sessions cannot be downloaded
individually. ``get_manifest()`` therefore streams the archive and extracts it on the fly,
which avoids storing both the archive and its contents. Use ``--max-sessions`` to stop
after the first few sessions.

TODO: this is a first draft that has only been run on the first two sessions of the
archive. The checks that raise an error below may be too strict for other sessions.
TODO: an interrupted download starts over from the beginning of the archive (sessions that
are already on disk are not rewritten, but they are transferred again).
"""

import datetime
import json
import logging
import shutil
import tarfile
import urllib.request
from argparse import ArgumentParser, Namespace
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import h5py
import numpy as np
import pandas as pd
import yaml

from torch_brain.data import (
    ArrayDict,
    BrainsetDescription,
    Data,
    DeviceDescription,
    Interval,
    IrregularTimeSeries,
    RegularTimeSeries,
    SessionDescription,
    SubjectDescription,
)
from torch_brain.pipeline import BrainsetPipeline

logging.basicConfig(level=logging.INFO)

ARCHIVE_NAME = "emg2qwerty-data-2021-08"
ARCHIVE_URL = f"https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/{ARCHIVE_NAME}.tar.gz"
NUM_SESSIONS = 1135

# The official splits are only available in the emg2qwerty repository. They are downloaded
# rather than copied here, since that repository is CC BY-NC-SA 4.0. Pinned to a commit.
SPLITS_URL = (
    "https://raw.githubusercontent.com/facebookresearch/emg2qwerty/"
    "3200d91eeb952cbed1f278e47d0cc56928334fd1/config/user"
)
NUM_PERSONALIZED_USERS = 8

SAMPLING_RATE = 2000.0  # Hz
NUM_ELECTRODES = 16  # per wrist

parser = ArgumentParser()
parser.add_argument("--redownload", action="store_true")
parser.add_argument("--reprocess", action="store_true")
parser.add_argument(
    "--max-sessions",
    type=int,
    default=NUM_SESSIONS,
    help="Only download and process this many sessions. The download stops once enough "
    "sessions have been extracted. Defaults to all sessions.",
)


class Pipeline(BrainsetPipeline):
    brainset_id = "sivakumar_mandel_emg2qwerty_2024"
    parser = parser

    @classmethod
    def get_manifest(cls, raw_dir: Path, args: Namespace) -> pd.DataFrame:
        sessions_dir = raw_dir / ARCHIVE_NAME
        num_available = len(list(sessions_dir.glob("*.hdf5")))
        if args.redownload or num_available < args.max_sessions:
            logging.info(f"Streaming sessions from {ARCHIVE_URL} (308 GB in total)")
            with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as stream:
                extract_sessions(
                    stream, sessions_dir, args.max_sessions, overwrite=args.redownload
                )

        splits = load_official_splits(raw_dir / "splits", overwrite=args.redownload)

        manifest = [
            {
                "session_id": path.stem,
                "path": path,
                "generic_split": splits["generic"].get(path.stem, "none"),
                "personalized_split": splits["personalized"].get(path.stem, "none"),
            }
            for path in sorted(sessions_dir.glob("*.hdf5"))[: args.max_sessions]
        ]
        return pd.DataFrame(manifest).set_index("session_id")

    def download(self, manifest_item: NamedTuple) -> tuple[Path, dict[str, str]]:
        # The files are already on disk, see get_manifest()
        return manifest_item.path, {
            "generic_assignment": manifest_item.generic_split,
            "personalized_assignment": manifest_item.personalized_split,
        }

    def process(self, download_output: tuple[Path, dict[str, str]]) -> None:
        path, split_assignments = download_output

        store_path = self.processed_dir / f"{path.stem}.h5"
        if store_path.exists() and not self.args.reprocess:
            self.update_status("Skipped Processing")
            return

        brainset_description = BrainsetDescription(
            id=self.brainset_id,
            origin_version="2021-08",
            derived_version="0.1.0",
            source="https://github.com/facebookresearch/emg2qwerty",
            description="emg2qwerty: 32-channel surface EMG from both wrists of 108 "
            "participants typing prompted text on a QWERTY keyboard, with key presses "
            "from a keylogger.",
            license="CC BY-NC-SA 4.0",
        )

        self.update_status("Loading HDF5")
        with h5py.File(path, "r") as file:
            group = file["emg2qwerty"]
            attrs = dict(group.attrs)
            unix_times = group["timeseries"]["time"]
            left = group["timeseries"]["emg_left"]
            right = group["timeseries"]["emg_right"]

        if attrs["session_name"] != path.stem:
            raise ValueError(f"{path.name} contains session {attrs['session_name']}")
        if float(attrs["daq_sample_rate"]) != SAMPLING_RATE:
            raise ValueError(f"Unexpected rate: {attrs['daq_sample_rate']} Hz")

        self.update_status("Extracting EMG")
        check_timestamps(unix_times)
        emg = RegularTimeSeries(
            signal=np.concatenate([left, right], axis=1),
            sampling_rate=SAMPLING_RATE,
        )

        self.update_status("Extracting Prompts and Keystrokes")
        prompts = extract_prompts(json.loads(attrs["prompts"]), unix_times)
        keystrokes = extract_keystrokes(
            json.loads(attrs["keystrokes"]), unix_times, prompts, emg.domain
        )

        data = Data(
            brainset=brainset_description,
            subject=SubjectDescription(id=str(attrs["user"]), species="HOMO_SAPIENS"),
            session=SessionDescription(
                id=path.stem,
                recording_date=datetime.datetime.fromtimestamp(
                    unix_times[0], tz=datetime.timezone.utc
                ),
                task="TYPING",
                condition=str(attrs["condition"]),
                # TODO: these are empty in the sessions seen so far. Check their format in
                # a session that has some.
                quality_check_tags=json.dumps(
                    np.asarray(attrs["quality_check_tags"]).astype(str).tolist()
                ),
            ),
            device=DeviceDescription(id="semg_rd", recording_tech="SURFACE_EMG"),
            emg=emg,
            channels=build_channels(),
            keystrokes=keystrokes,
            prompts=prompts,
            splits=Data(**split_assignments, domain=emg.domain),
            domain=emg.domain,
        )

        self.update_status("Storing")
        data.save(store_path)


def extract_sessions(
    stream, sessions_dir: Path, max_sessions: int, overwrite: bool = False
) -> None:
    r"""Extract sessions from a streamed ``.tar.gz`` into ``sessions_dir``, until there
    are ``max_sessions`` of them (or the archive ends).

    Args:
        stream: Binary file-like object of the archive. Only needs to support ``read()``.
        sessions_dir: Directory to write to. The folders in the archive are ignored.
        max_sessions: Number of sessions after which to stop.
        overwrite: Whether to replace files that exist already.
    """
    sessions_dir.mkdir(parents=True, exist_ok=True)
    num_sessions = 0
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name).name
            is_session = name.endswith(".hdf5")
            if not member.isfile() or not (is_session or name == "metadata.csv"):
                continue

            path = sessions_dir / name
            if overwrite or not path.exists():
                # Write to a temporary file, so that an interrupted download does not
                # leave a truncated session behind
                tmp_path = path.with_name(f"{name}.part")
                with open(tmp_path, "wb") as file:
                    shutil.copyfileobj(archive.extractfile(member), file)
                tmp_path.replace(path)
                logging.info(f"Extracted {name}")

            num_sessions += is_session
            if num_sessions >= max_sessions:
                return


def load_official_splits(
    splits_dir: Path, overwrite: bool = False
) -> dict[str, dict[str, str]]:
    r"""Load the official benchmark splits, downloading them if needed.

    Returns:
        For both the ``"generic"`` and ``"personalized"`` benchmark, a dictionary from
        session name to ``"train"``, ``"valid"`` or ``"test"``. Sessions that are not part
        of a benchmark are missing from its dictionary.
    """
    splits_dir.mkdir(parents=True, exist_ok=True)
    users = [f"user{i}" for i in range(NUM_PERSONALIZED_USERS)]
    splits = {"generic": {}, "personalized": {}}
    for name in ["generic", *users]:
        path = splits_dir / f"{name}.yaml"
        if overwrite or not path.exists():
            with urllib.request.urlopen(f"{SPLITS_URL}/{name}.yaml", timeout=60) as r:
                path.write_bytes(r.read())

        config = yaml.safe_load(path.read_text())["dataset"]
        benchmark = "generic" if name == "generic" else "personalized"
        for split, upstream_split in [
            ("train", "train"),
            ("valid", "val"),
            ("test", "test"),
        ]:
            for entry in config[upstream_split]:
                splits[benchmark][entry["session"]] = split
    return splits


def check_timestamps(unix_times: np.ndarray) -> None:
    r"""Raise an error if samples are out of order or missing."""
    dt = np.diff(unix_times)
    if (dt < 0).any():
        raise ValueError("EMG timestamps are not sorted")
    # TODO: if some sessions do have gaps, use RegularTimeSeries.from_gappy_timeseries()
    if dt.max() > 2 / SAMPLING_RATE:
        raise ValueError(f"EMG has a gap of {dt.max():.4f} s")


def to_recording_time(times: np.ndarray, unix_times: np.ndarray) -> np.ndarray:
    r"""Convert unix times to seconds since the first EMG sample, counted in EMG samples.

    The EMG timestamps are corrected for clock drift upstream, so they deviate from an
    exact 2 kHz grid by several milliseconds over a session. We store EMG on the exact
    grid, so events have to be placed relative to the samples they coincided with. Only
    subtracting the start time would misalign them.

    Args:
        times: Unix times to convert.
        unix_times: Unix time of each EMG sample.
    """
    samples = np.interp(times, unix_times, np.arange(len(unix_times)))
    # np.interp clips times outside of the recording, so extrapolate those
    samples += np.minimum(times - unix_times[0], 0) * SAMPLING_RATE
    samples += np.maximum(times - unix_times[-1], 0) * SAMPLING_RATE
    return samples / SAMPLING_RATE


def extract_prompts(prompts: list[dict], unix_times: np.ndarray) -> Interval:
    r"""Extract the text prompts. The other entries are setup stages without any text."""
    prompts = [p for p in prompts if p["name"] == "text_prompt"]
    if len(prompts) == 0:
        raise ValueError("Session has no text prompts")

    start = np.array([p["start"] for p in prompts], dtype=np.float64)
    end = np.array([p["end"] for p in prompts], dtype=np.float64)
    # "⏎" is the only non-ASCII character that we know of, and HDF5 needs ASCII
    text = [p["payload"]["text"].replace("⏎", "\n") for p in prompts]
    intervals = Interval(
        start=to_recording_time(start, unix_times),
        end=to_recording_time(end, unix_times),
        text=np.array(text),
    )
    if not intervals.is_disjoint():
        raise ValueError("Text prompts overlap")
    intervals.sort()
    return intervals


def extract_keystrokes(
    keystrokes: list[dict],
    unix_times: np.ndarray,
    prompts: Interval,
    domain: Interval,
) -> IrregularTimeSeries:
    r"""Extract the key presses, with the release times as an additional time attribute.

    About half of the presses overlap with the next one, so these cannot be stored as an
    :obj:`Interval`.

    Only keys that were pressed during a text prompt are kept. Anything typed before that
    is not prompted text, so it could be personal.
    """
    press = np.array([k["start"] for k in keystrokes], dtype=np.float64)
    release = np.array([k["end"] for k in keystrokes], dtype=np.float64)
    press = to_recording_time(press, unix_times)
    release = to_recording_time(release, unix_times)

    prompt_index = np.searchsorted(prompts.start, press, side="right") - 1
    keep = (prompt_index >= 0) & (press < prompts.end[prompt_index])
    keep &= press < domain.end[-1]
    if (num_dropped := (~keep).sum()) > 0:
        logging.info(f"Dropped {num_dropped} key presses outside of the text prompts")

    series = IrregularTimeSeries(
        timestamps=press[keep],
        release=release[keep],
        key=np.array([k["key"] for k in keystrokes], dtype=str)[keep],
        timekeys=["timestamps", "release"],
        domain=domain,
    )
    series.sort()
    return series


def build_channels() -> ArrayDict:
    r"""Channel metadata, in the same order as the columns of the EMG signal."""
    side = np.repeat(["left", "right"], NUM_ELECTRODES)
    electrode = np.tile(np.arange(NUM_ELECTRODES), 2)
    return ArrayDict(
        id=np.array([f"{s}_{e:02d}" for s, e in zip(side, electrode, strict=True)]),
        type=np.full(len(side), "EMG"),
        side=side,
        electrode=electrode,
    )
