# /// brainset-pipeline
# python-version = "3.11"
# dependencies = ["dandi>=0.85,<1"]
# ///

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO

from torch_brain.data import (
    ArrayDict,
    BrainsetDescription,
    Data,
    DeviceDescription,
    Interval,
    IrregularTimeSeries,
    SessionDescription,
    SubjectDescription,
)
from torch_brain.pipeline import BrainsetPipeline
from torch_brain.utils.dandi import download_file, get_nwb_asset_list

parser = ArgumentParser()
parser.add_argument("--redownload", action="store_true")
parser.add_argument("--reprocess", action="store_true")


class Pipeline(BrainsetPipeline):
    brainset_id = "perich_miller_tutorial_2018"
    parser = parser

    @classmethod
    def get_manifest(cls, raw_dir, args):
        rows = []
        for asset in get_nwb_asset_list("DANDI:000688/0.250122.1735"):
            # e.g. sub-C/sub-C_ses-CO-20131003_behavior+ecephys.nwb
            if "ses-CO" in asset.path:  # only the center-out task
                recording_id = Path(asset.path).stem.split("_behavior")[0]
                rows.append(
                    {
                        "recording_id": recording_id,
                        "path": asset.path,
                        "url": asset.download_url,
                    }
                )
        return pd.DataFrame(rows).set_index("recording_id").sort_index()

    def download(self, manifest_item):
        self.update_status("DOWNLOADING")
        nwb_path = download_file(
            manifest_item.path,
            manifest_item.url,
            self.raw_dir,
            overwrite=self.args.redownload,
        )
        return manifest_item.Index, nwb_path

    def process(self, download_output):
        recording_id, nwb_path = download_output

        output_path = self.processed_dir / f"{recording_id}.h5"
        if output_path.exists() and not self.args.reprocess:
            self.update_status("Skipped Processing")
            return

        self.update_status("Loading NWB")
        io = NWBHDF5IO(nwb_path, "r")
        nwbfile = io.read()

        self.update_status("Extracting Spikes")
        unit_table = nwbfile.units.to_dataframe()
        spike_times = list(unit_table["spike_times"])  # one array per unit
        spike_counts = [len(times) for times in spike_times]

        spikes = IrregularTimeSeries(
            timestamps=np.concatenate(spike_times),  # in seconds
            unit_index=np.repeat(np.arange(len(spike_times)), spike_counts),
        )
        spikes.sort()

        units = ArrayDict(
            id=np.array([f"unit_{i}" for i in unit_table.index]),
            spike_count=np.array(spike_counts),
        )

        self.update_status("Extracting Behavior")
        cursor_pos = nwbfile.processing["behavior"]["Position"]["cursor_pos"]
        cursor = IrregularTimeSeries(
            timestamps=cursor_pos.timestamps[:],  # in seconds
            pos=cursor_pos.data[:],  # shape (n_timestamps, 2), in cm
        )

        trial_table = nwbfile.trials.to_dataframe()
        trials = Interval(
            start=trial_table["start_time"].to_numpy(),
            end=trial_table["stop_time"].to_numpy(),
            go_cue_time=trial_table["go_cue_time"].to_numpy(),
            target_dir=trial_table["target_dir"].to_numpy(),  # in radians
            is_successful=(trial_table["result"] == "R").to_numpy(),
            timekeys=["go_cue_time"],
        )

        brainset = BrainsetDescription(
            id=self.brainset_id,
            origin_version="0.250122.1735",
            derived_version="1.0.0",
            source="https://dandiarchive.org/dandiset/000688",
            description="Motor cortex spikes during a center-out reaching task.",
        )
        subject = SubjectDescription(
            id=nwbfile.subject.subject_id, species="MACACA_MULATTA"
        )
        session = SessionDescription(
            id=recording_id, recording_date=nwbfile.session_start_time
        )
        device = DeviceDescription(id=recording_id, recording_tech="UTAH_ARRAY_SPIKES")

        io.close()

        successful_trials = trials.select_by_mask(trials.is_successful)
        train, valid, test = successful_trials.split(
            [0.7, 0.1, 0.2], shuffle=True, random_seed=42
        )

        data = Data(
            brainset=brainset,
            subject=subject,
            session=session,
            device=device,
            spikes=spikes,
            units=units,
            cursor=cursor,
            trials=trials,
            train_domain=train,
            valid_domain=valid,
            test_domain=test,
            domain=cursor.domain,
        )

        self.update_status("Storing")
        data.save(output_path)
