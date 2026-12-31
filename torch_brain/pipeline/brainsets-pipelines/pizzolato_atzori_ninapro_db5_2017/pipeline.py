# /// brainset-pipeline
# python-version = "3.11"
# dependencies = ["scipy>=1.10.1"]
# ///
"""Ninapro DB5 (Pizzolato et al., PLoS ONE 2017): surface EMG from two Myo armbands with
an accelerometer and a data glove, 10 participants, 52 hand movements.

The data is released under CC BY-ND 4.0 (https://zenodo.org/records/1000116), which does
not allow sharing modified versions. This includes the processed files.
"""

import hashlib
import io
import re
import urllib.request
import zipfile
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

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

parser = ArgumentParser()
parser.add_argument("--redownload", action="store_true")
parser.add_argument("--reprocess", action="store_true")

ZENODO_RECORD = "1000116"
MD5 = {
    "s1": "bb63c22179b4a750bac2499aecd72021",
    "s2": "9d91c5a524123e950cd7cab3b42887ae",
    "s3": "700d15737cd5219cf9e9a0370670f246",
    "s4": "0eac484016793b28481d786a0f73e270",
    "s5": "0ff40dd987a67f5b2770671504fc9b23",
    "s6": "850e853dd6dfd0170fa38189509133d1",
    "s7": "e55ee99af5fb924a6a8d8500752b6d78",
    "s8": "281c62eade1ffd58579b57aa36df579d",
    "s9": "622e562482f5b9c9b10d6cfe7b3d1636",
    "s10": "765d22dbe4241c67f3b6dbacf79fc901",
}

SAMPLING_RATE = 200.0  # Hz
# Number of movements in exercises 1 (fingers), 2 (hand configurations and wrist) and
# 3 (grasping and functional movements)
NUM_MOVEMENTS = {1: 12, 2: 17, 3: 23}
NUM_REPETITIONS = 6

# The usual split trains on repetitions 1, 3, 4, 6 and tests on 2 and 5. As in MyoBench
# (arXiv:2611.08199), repetition 2 is used for validation instead.
SPLIT_REPETITIONS = {"train": (1, 3, 4, 6), "valid": (2,), "test": (5,)}


class Pipeline(BrainsetPipeline):
    brainset_id = "pizzolato_atzori_ninapro_db5_2017"
    parser = parser

    @classmethod
    def get_manifest(cls, raw_dir, args) -> pd.DataFrame:
        # One item per participant, which gives three recordings
        url = f"https://zenodo.org/records/{ZENODO_RECORD}/files"
        manifest = [
            {"id": subject, "url": f"{url}/{subject}.zip?download=1", "md5": md5}
            for subject, md5 in MD5.items()
        ]
        return pd.DataFrame(manifest).set_index("id")

    def download(self, manifest_item) -> Path:
        self.update_status("DOWNLOADING")
        fpath = self.raw_dir / f"{manifest_item.Index}.zip"
        if fpath.exists() and not self.args.redownload:
            return fpath
        with urllib.request.urlopen(manifest_item.url, timeout=60) as response:
            content = response.read()
        if hashlib.md5(content).hexdigest() != manifest_item.md5:
            raise ValueError(f"Wrong checksum for {manifest_item.url}")
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = fpath.with_suffix(".tmp")
        tmp_path.write_bytes(content)
        tmp_path.replace(fpath)
        return fpath

    def process(self, fpath: Path) -> None:
        with zipfile.ZipFile(fpath) as archive:
            names = sorted(n for n in archive.namelist() if n.endswith(".mat"))
            if len(names) != len(NUM_MOVEMENTS):
                raise ValueError(f"Unexpected files in {fpath.name}: {names}")
            for name in names:
                subject, exercise = parse_filename(name)
                recording_id = f"s{subject:02d}_e{exercise}"
                store_path = self.processed_dir / f"{recording_id}.h5"
                if store_path.exists() and not self.args.reprocess:
                    self.update_status(f"Skipped {recording_id}")
                    continue
                self.update_status(f"Processing {recording_id}")
                mat = loadmat(io.BytesIO(archive.read(name)))
                build_data(mat, subject, exercise, self.brainset_id).save(store_path)


def parse_filename(path: str) -> tuple[int, int]:
    r"""``s2/S2_E1_A1.mat`` -> ``(2, 1)``.

    The ``subject`` and ``exercise`` fields inside of the files are not reliable:
    ``subject`` is 11 for participant 2, and ``exercise`` is 3, 1, 2 for exercises
    1, 2, 3. The number of movements matches the exercises in the file names."""
    m = re.fullmatch(r"S(\d+)_E([123])_A1\.mat", path.split("/")[-1])
    if m is None:
        raise ValueError(f"Unexpected file name: {path}")
    return int(m.group(1)), int(m.group(2))


def build_data(mat: dict, subject: int, exercise: int, brainset_id: str) -> Data:
    if mat["frequency"].item() != SAMPLING_RATE:
        raise ValueError(f"Unexpected sampling rate: {mat['frequency'].item()}")
    recording_id = f"s{subject:02d}_e{exercise}"

    emg = RegularTimeSeries(signal=mat["emg"], sampling_rate=SAMPLING_RATE)
    domain = emg.domain
    accelerometer = RegularTimeSeries(acc=mat["acc"], sampling_rate=SAMPLING_RATE)
    glove = RegularTimeSeries(sensors=mat["glove"], sampling_rate=SAMPLING_RATE)

    # labels corrected by the authors to match the actual movements
    movements = extract_movements(mat["restimulus"], mat["rerepetition"], exercise)
    # what was shown to the participant
    prompts = extract_movements(mat["stimulus"], mat["repetition"], exercise)

    data = Data(
        brainset=BrainsetDescription(
            id=brainset_id,
            origin_version=f"zenodo/{ZENODO_RECORD}",
            derived_version="1.0.0",
            source=f"https://zenodo.org/records/{ZENODO_RECORD}",
            description="Ninapro DB5: surface EMG from two Myo armbands (16 channels), "
            "with an accelerometer and an uncalibrated data glove. 10 participants "
            "repeat 52 hand movements 6 times, over 3 exercises.",
            license="CC-BY-ND-4.0",
        ),
        subject=SubjectDescription(
            id=f"s{subject:02d}",
            species="HOMO_SAPIENS",
            age=float(mat["age"].item()) * 365.25,  # in days
            sex=mat["gender"].item().upper(),
            height_cm=float(mat["height"].item()),
            weight_kg=float(mat["weight"].item()),
            handedness={"r": "right", "l": "left"}[mat["laterality"].item()],
            forearm_circumference_cm=float(mat["circumference"].item()),
        ),
        session=SessionDescription(
            id=recording_id, task="HAND_MOVEMENTS", exercise=exercise
        ),
        device=DeviceDescription(id="double_myo", recording_tech="SURFACE_EMG"),
        emg=emg,
        channels=ArrayDict(
            id=np.array([f"myo{a}_ch{c}" for a in (1, 2) for c in range(1, 9)]),
            type=np.full(16, "emg"),
            armband=np.repeat([1, 2], 8),  # 1 is closer to the elbow
            electrode=np.tile(np.arange(1, 9), 2),
        ),
        accelerometer=accelerometer,
        glove=glove,
        movements=movements,
        prompts=prompts,
        domain=domain,
    )
    for split, repetitions in SPLIT_REPETITIONS.items():
        selected = movements.select_by_mask(np.isin(movements.repetition, repetitions))
        setattr(data, f"{split}_domain", Interval(selected.start, selected.end))
    return data


def extract_movements(
    label: np.ndarray, repetition: np.ndarray, exercise: int
) -> Interval:
    r"""Convert per-sample labels to one interval per repetition of a movement. Rest
    (label 0) is left out. ``movement`` goes from 1 to 52 across the exercises."""
    label, repetition = label.ravel().astype(int), repetition.ravel().astype(int)
    changes = np.flatnonzero((np.diff(label) != 0) | (np.diff(repetition) != 0)) + 1
    first = np.concatenate([[0], changes])
    last = np.concatenate([changes, [len(label)]])
    keep = label[first] > 0
    first, last = first[keep], last[keep]

    num_movements = NUM_MOVEMENTS[exercise]
    found = sorted(zip(label[first].tolist(), repetition[first].tolist(), strict=True))
    expected = [
        (m, r)
        for m in range(1, num_movements + 1)
        for r in range(1, NUM_REPETITIONS + 1)
    ]
    if found != expected:
        raise ValueError(f"Unexpected movements or repetitions in exercise {exercise}")

    offset = sum(n for e, n in NUM_MOVEMENTS.items() if e < exercise)
    return Interval(
        start=first / SAMPLING_RATE,
        end=last / SAMPLING_RATE,
        movement=label[first] + offset,
        repetition=repetition[first],
    )
