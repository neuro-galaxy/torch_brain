# /// brainset-pipeline
# python-version = "3.11"
# dependencies = ["boto3~=1.41.0", "mne~=1.11.0"]
# ///

from argparse import ArgumentParser

import mne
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
from torch_brain.utils.s3 import download_object, get_object_list

BUCKET = "physionet-open"
PREFIX = "sleep-edfx/1.0.0/sleep-cassette/"

parser = ArgumentParser()
parser.add_argument("--redownload", action="store_true")
parser.add_argument("--reprocess", action="store_true")


class Pipeline(BrainsetPipeline):
    brainset_id = "kemp_sleep_tutorial_2013"
    parser = parser

    @classmethod
    def get_manifest(cls, raw_dir, args):
        filenames = get_object_list(BUCKET, PREFIX)
        # The first 6 characters identify the recording, e.g.
        # SC4001E0-PSG.edf and SC4001EC-Hypnogram.edf
        signals = {f[:6]: f for f in filenames if f.endswith("PSG.edf")}
        stages = {f[:6]: f for f in filenames if f.endswith("Hypnogram.edf")}
        return pd.DataFrame({"signal_file": signals, "stages_file": stages})

    def download(self, manifest_item):
        self.update_status("DOWNLOADING")
        paths = []
        for filename in (manifest_item.signal_file, manifest_item.stages_file):
            path = download_object(
                BUCKET,
                PREFIX + filename,
                self.raw_dir / filename,
                redownload=self.args.redownload,
            )
            paths.append(path)
        signal_path, stages_path = paths
        return manifest_item.Index, signal_path, stages_path

    def process(self, download_output):
        recording_id, signal_path, stages_path = download_output

        output_path = self.processed_dir / f"{recording_id}.h5"
        if output_path.exists() and not self.args.reprocess:
            self.update_status("Skipped Processing")
            return

        self.update_status("Loading EDF")
        raw = mne.io.read_raw_edf(signal_path, include=["EEG Fpz-Cz", "EEG Pz-Oz"])
        annotations = mne.read_annotations(stages_path)

        self.update_status("Extracting EEG")
        eeg = RegularTimeSeries(
            signal=raw.get_data().T,  # shape (n_samples, n_channels), in volts
            sampling_rate=raw.info["sfreq"],  # in Hz
        )

        channels = ArrayDict(
            id=np.array(raw.ch_names),
            type=np.array(raw.get_channel_types()),
        )

        self.update_status("Extracting Sleep Stages")
        stages = Interval(
            start=annotations.onset,  # in seconds
            end=annotations.onset + annotations.duration,
            stage=annotations.description.astype(str),
        )

        brainset = BrainsetDescription(
            id=self.brainset_id,
            origin_version="1.0.0",
            derived_version="1.0.0",
            source="https://www.physionet.org/content/sleep-edfx/1.0.0/",
            description="Whole-night EEG recordings with sleep stages.",
        )
        # SC4001 is the first night of subject SC400
        subject = SubjectDescription(id=recording_id[:5], species="HOMO_SAPIENS")
        session = SessionDescription(
            id=recording_id, recording_date=raw.info["meas_date"]
        )
        device = DeviceDescription(id=recording_id, recording_tech="POLYSOMNOGRAPHY")

        scored_stages = stages.select_by_mask(stages.stage != "Sleep stage ?")
        epochs = scored_stages.subdivide(30.0, drop_short=True)  # 30s long
        train, valid, test = epochs.split([0.7, 0.1, 0.2], shuffle=True, random_seed=42)

        data = Data(
            brainset=brainset,
            subject=subject,
            session=session,
            device=device,
            eeg=eeg,
            channels=channels,
            stages=stages,
            train_domain=train,
            valid_domain=valid,
            test_domain=test,
            domain=eeg.domain,
        )

        self.update_status("Storing")
        data.save(output_path)
