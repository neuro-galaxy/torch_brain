# /// brainset-pipeline
# python-version = "3.11"
# dependencies = [
#   "mne~=1.11.0",
#   "boto3~=1.41.0",
# ]
# ///

"""PhysioNet-MI: the EEG Motor Movement/Imagery Dataset (EEGMMIDB) from PhysioNet.

Source: https://physionet.org/content/eegmmidb/1.0.0/

64-channel EEG from 109 subjects, who did 14 runs each. Each run is stored as a separate
recording: ``S001R04`` is run 4 of subject 1.

- Runs 1-2 are one-minute baselines, with eyes open and eyes closed.
- Runs 3-14 are two-minute task runs. Rest trials alternate with movement trials, where
  the subject moves (or imagines moving) the left or right fist, or both fists or feet.
  ``RUNS`` lists the task of each run. Trials are ~4.1 s long.

The sampling rate is 160 Hz, except for the task runs of S088, S092 and S100. Those are
sampled at 128 Hz, and their movement trials are ~5.1 s long.

Signals are not filtered, re-referenced or resampled.
"""

from argparse import ArgumentParser
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from torch_brain.data import (
    BrainsetDescription,
    Data,
    DeviceDescription,
    Interval,
    SessionDescription,
    SubjectDescription,
)
from torch_brain.pipeline import BrainsetPipeline
from torch_brain.utils.mne import extract_channels, extract_signal
from torch_brain.utils.s3 import download_object

NUM_SUBJECTS = 109

# run number -> (task, meaning of the T1 annotation, meaning of the T2 annotation)
RUNS = {
    1: ("REST_EYES_OPEN", "rest", "rest"),
    2: ("REST_EYES_CLOSED", "rest", "rest"),
    3: ("MOTOR_EXECUTION", "left_fist", "right_fist"),
    4: ("MOTOR_IMAGERY", "left_fist", "right_fist"),
    5: ("MOTOR_EXECUTION", "both_fists", "both_feet"),
    6: ("MOTOR_IMAGERY", "both_fists", "both_feet"),
    7: ("MOTOR_EXECUTION", "left_fist", "right_fist"),
    8: ("MOTOR_IMAGERY", "left_fist", "right_fist"),
    9: ("MOTOR_EXECUTION", "both_fists", "both_feet"),
    10: ("MOTOR_IMAGERY", "both_fists", "both_feet"),
    11: ("MOTOR_EXECUTION", "left_fist", "right_fist"),
    12: ("MOTOR_IMAGERY", "left_fist", "right_fist"),
    13: ("MOTOR_EXECUTION", "both_fists", "both_feet"),
    14: ("MOTOR_IMAGERY", "both_fists", "both_feet"),
}

parser = ArgumentParser()
parser.add_argument("--redownload", action="store_true")
parser.add_argument("--reprocess", action="store_true")


class Pipeline(BrainsetPipeline):
    brainset_id = "physionet_mi_2009"
    bucket = "physionet-open"
    prefix = "eegmmidb/1.0.0"
    parser = parser

    @classmethod
    def get_manifest(cls, raw_dir: Path, args) -> pd.DataFrame:
        rows = [
            {"session_id": f"S{subject:03d}R{run:02d}", "subject": f"S{subject:03d}"}
            for subject in range(1, NUM_SUBJECTS + 1)
            for run in RUNS
        ]
        return pd.DataFrame(rows).set_index("session_id")

    def download(self, manifest_item) -> Path:
        self.update_status("DOWNLOADING")
        filename = f"{manifest_item.subject}/{manifest_item.Index}.edf"
        path = download_object(
            self.bucket,
            f"{self.prefix}/{filename}",
            self.raw_dir / filename,
            redownload=self.args.redownload,
        )
        if path is None:
            raise FileNotFoundError(f"{filename} not found in s3://{self.bucket}")
        return path

    def process(self, download_output: Path) -> None:
        edf_path = download_output
        session_id = edf_path.stem

        output_path = self.processed_dir / f"{session_id}.h5"
        if output_path.exists() and not self.args.reprocess:
            self.update_status("Skipped Processing")
            return

        self.update_status("PROCESSING")
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
        mne.datasets.eegbci.standardize(raw)  # "Fc5." -> "FC5"

        task, t1, t2 = RUNS[int(session_id[-2:])]
        trials = extract_trials(raw.annotations, {"T0": "rest", "T1": t1, "T2": t2})

        # Files are zero-padded to a whole number of seconds after the last trial
        raw.crop(tmax=trials.end[-1], include_tmax=False)
        eeg = extract_signal(raw)
        # MNE returns float64, but float32 is enough for the 16-bit integers in the EDF
        eeg.signal = eeg.signal.astype(np.float32)

        data = Data(
            brainset=BrainsetDescription(
                id=self.brainset_id,
                origin_version="1.0.0",
                derived_version="1.0.0",
                source="https://physionet.org/content/eegmmidb/1.0.0/",
                description="64-channel EEG from 109 subjects performing real and "
                "imagined movements of the fists and feet.",
            ),
            subject=SubjectDescription(id=session_id[:4], species="HOMO_SAPIENS"),
            session=SessionDescription(id=session_id, task=task),
            device=DeviceDescription(id=session_id, recording_tech="EEG"),
            eeg=eeg,
            channels=extract_channels(raw),
            trials=trials,
        )

        self.update_status("Storing")
        data.save(output_path)


def extract_trials(
    annotations: mne.Annotations, code_to_movement: dict[str, str]
) -> Interval:
    r"""Convert the T0/T1/T2 annotations of a run into trials."""
    # Trials are contiguous, but onsets after 100 s are rounded to 0.1 s in the EDF
    # annotations. Durations are not, so they give the exact boundaries.
    boundaries = np.concatenate([[0.0], np.cumsum(annotations.duration)])

    return Interval(
        start=boundaries[:-1],
        end=boundaries[1:],
        movement=np.array([code_to_movement[code] for code in annotations.description]),
    )
