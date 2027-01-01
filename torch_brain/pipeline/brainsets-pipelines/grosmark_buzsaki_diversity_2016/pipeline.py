# /// brainset-pipeline
# python-version = "3.11"
# # pynwb: the files use version 2.11 of the NWB schema, which 3.x cannot read
# dependencies = ["dandi>=0.85,<1", "pynwb>=4.3,<5"]
# ///
"""Grosmark & Buzsáki 2016: LFP and sorted units from bilateral silicon probes in
hippocampal CA1 of four rats, running on a novel maze.

Each original recording is a rest/sleep epoch (PRE), a maze epoch (MAZE), and another
rest/sleep epoch (POST), 6 to 10 hours in total. Only the MAZE epoch is extracted.
"""

import datetime
import re
from argparse import ArgumentParser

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
    RegularTimeSeries,
    SessionDescription,
)
from torch_brain.pipeline import BrainsetPipeline
from torch_brain.utils.dandi import (
    download_file,
    extract_subject_from_nwb,
    get_nwb_asset_list,
)

parser = ArgumentParser()
parser.add_argument("--redownload", action="store_true")
parser.add_argument("--reprocess", action="store_true")

# Fractions of the MAZE epoch, in chronological order. The rest is the test split.
TRAIN_FRACTION = 0.7
VALID_FRACTION = 0.1


class Pipeline(BrainsetPipeline):
    brainset_id = "grosmark_buzsaki_diversity_2016"
    dandiset_id = "DANDI:000044/0.261106.0236"
    parser = parser

    @classmethod
    def get_manifest(cls, raw_dir, args) -> pd.DataFrame:
        manifest = []
        for asset in get_nwb_asset_list(cls.dandiset_id):
            subject, date = parse_filename(asset.path)
            manifest.append(
                {
                    "id": f"{subject}_{date:%Y%m%d}",
                    "path": asset.path,
                    "url": asset.download_url,
                }
            )
        return pd.DataFrame(manifest).set_index("id")

    def download(self, manifest_item):
        self.update_status("DOWNLOADING")
        return download_file(
            manifest_item.path,
            manifest_item.url,
            self.raw_dir,
            overwrite=self.args.redownload,
        )

    def process(self, fpath):
        subject_id, date = parse_filename(str(fpath))
        session_id = f"{subject_id}_{date:%Y%m%d}"
        store_path = self.processed_dir / f"{session_id}.h5"
        if store_path.exists() and not self.args.reprocess:
            self.update_status("Skipped Processing")
            return

        brainset_description = BrainsetDescription(
            id=self.brainset_id,
            origin_version="dandi/000044/0.261106.0236",
            derived_version="1.0.0",
            source="https://dandiarchive.org/dandiset/000044",
            description="LFP and sorted units from bilateral silicon probes in "
            "hippocampal CA1 of four rats running on a novel maze. Only the MAZE epoch "
            "is included, not the rest/sleep epochs before and after it.",
        )
        session_description = SessionDescription(
            id=session_id, recording_date=date, task="NAVIGATION"
        )
        device_description = DeviceDescription(
            id=session_id, recording_tech="SILICON_PROBE_SPIKES_AND_LFP"
        )

        self.update_status("Loading NWB")
        with NWBHDF5IO(fpath, "r") as io:
            nwbfile = io.read()
            subject = extract_subject_from_nwb(nwbfile)
            maze_start, maze_end = get_maze_epoch(nwbfile)

            self.update_status("Extracting LFP")
            lfp, channels = extract_lfp(nwbfile, maze_start, maze_end)
            domain = lfp.domain

            self.update_status("Extracting Spikes")
            spikes, units = extract_spikes(nwbfile, domain)

            self.update_status("Extracting Behavior")
            position, run_intervals = extract_position(nwbfile)
            trials = extract_trials(nwbfile)

        data = Data(
            brainset=brainset_description,
            subject=subject,
            session=session_description,
            device=device_description,
            lfp=lfp,
            channels=channels,
            spikes=spikes,
            units=units,
            position=position,
            run_intervals=run_intervals,
            trials=trials,
            domain=domain,
        )
        data.train_domain, data.valid_domain, data.test_domain = split_domain(domain)

        self.update_status("Storing")
        data.save(store_path)


def parse_filename(path: str) -> tuple[str, datetime.datetime]:
    r"""``sub-Buddy_ses-Buddy-06272013_behavior+ecephys.nwb`` ->
    ``("buddy", datetime(2013, 6, 27))``."""
    name = path.split("/")[-1]
    m = re.fullmatch(r"sub-(\w+)_ses-\1-(\d{8})_behavior\+ecephys\.nwb", name)
    if m is None:
        raise ValueError(f"Unexpected file name: {name}")
    return m.group(1).lower(), datetime.datetime.strptime(m.group(2), "%m%d%Y")


def get_maze_epoch(nwbfile) -> tuple[float, float]:
    epochs = nwbfile.epochs.to_dataframe()
    maze = epochs[epochs["label"] == "MAZE"]
    if len(maze) != 1:
        raise ValueError(f"Expected one MAZE epoch, found {len(maze)}")
    return float(maze["start_time"].iloc[0]), float(maze["stop_time"].iloc[0])


def extract_lfp(
    nwbfile, start: float, end: float
) -> tuple[RegularTimeSeries, ArrayDict]:
    r"""LFP samples in ``[start, end)``. They are kept as the original int16 values to
    halve the file size: multiply by ``channels.volts_per_count`` to get volts."""
    series = nwbfile.processing["ecephys"]["LFP"]["lfp"]
    if series.offset != 0:
        raise ValueError(f"Unexpected LFP offset: {series.offset}")
    rate, t0 = float(series.rate), float(series.starting_time)
    # the margin keeps a start that falls on a sample from being rounded up past it
    first = max(int(np.ceil((start - t0) * rate - 1e-6)), 0)
    last = min(int(np.ceil((end - t0) * rate - 1e-6)), series.data.shape[0])
    lfp = RegularTimeSeries(
        signal=series.data[first:last],
        sampling_rate=rate,
        domain_start=t0 + first / rate,
    )

    electrodes = series.electrodes.to_dataframe()
    if len(electrodes) != lfp.signal.shape[1]:
        raise ValueError("Number of electrodes and LFP channels do not match")
    channels = ArrayDict(
        id=np.array([f"ch{i:03d}" for i in electrodes["channel_id"]]),
        type=np.full(len(electrodes), "lfp"),
        hemisphere=electrodes["hemisphere"].to_numpy().astype("U"),
        shank=electrodes["spike_group"].to_numpy(),
        shank_position=electrodes["shank_electrode_number"].to_numpy(),
        # left out of the analysis by the authors
        bad=electrodes["bad_electrode"].to_numpy().astype(bool),
        volts_per_count=np.full(len(electrodes), float(series.conversion)),
    )
    return lfp, channels


def extract_spikes(nwbfile, domain: Interval) -> tuple[IrregularTimeSeries, ArrayDict]:
    r"""Spikes within ``domain``. Units that are silent on the maze are kept."""
    table = nwbfile.units
    start, end = domain.start[0], domain.end[-1]
    timestamps, unit_index = [], []
    for i in range(len(table)):
        t = np.asarray(table["spike_times"][i], dtype=np.float64)
        t = t[(t >= start) & (t < end)]
        timestamps.append(t)
        unit_index.append(np.full(len(t), i, dtype=np.int64))

    spikes = IrregularTimeSeries(
        timestamps=np.concatenate(timestamps),
        unit_index=np.concatenate(unit_index),
        domain=domain,
    )
    spikes.sort()

    shank = table["spike_group"][:]
    cluster = table["cluster_id"][:]
    units = ArrayDict(
        id=np.array(
            [f"shank{s}/cluster{c}" for s, c in zip(shank, cluster, strict=True)]
        ),
        cell_type=np.array(table["cell_type"][:]).astype("U"),
        hemisphere=np.array(table["hemisphere"][:]).astype("U"),
        shank=np.asarray(shank),
        count=np.array([len(t) for t in timestamps]),
    )
    if len(np.unique(units.id)) != len(units):
        raise ValueError("Unit ids are not unique")
    return spikes, units


def extract_position(nwbfile) -> tuple[RegularTimeSeries, Interval]:
    r"""Position on the maze, in meters. Samples without tracking are NaN.
    ``linear`` is also NaN whenever the authors did not linearize the position, which is
    most of the time outside of runs. ``run_intervals`` is where it is available."""
    container = nwbfile.processing["behavior"]["position"]
    xy, linear = container["position_2d"], container["linearized_position"]
    if (xy.rate, xy.starting_time) != (linear.rate, linear.starting_time):
        raise ValueError("2D and linearized position have different time bases")
    position = RegularTimeSeries(
        xy=xy.data[:].astype(np.float32),
        linear=linear.data[:].astype(np.float32),
        sampling_rate=float(xy.rate),
        domain_start=float(xy.starting_time),
    )
    return position, mask_to_interval(~np.isnan(position.linear), position.timestamps)


def mask_to_interval(mask: np.ndarray, timestamps: np.ndarray) -> Interval:
    r"""Each run of ``True`` samples ``i..j`` becomes
    ``[timestamps[i], timestamps[j]]``, plus a small margin so that sample ``j`` is
    inside despite the end being exclusive."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    first, last = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return Interval(start=timestamps[first] - 1e-6, end=timestamps[last] + 1e-6)


def extract_trials(nwbfile) -> Interval:
    r"""Laps. Sessions without a trial table get an empty interval."""
    if nwbfile.trials is None:
        return Interval(
            start=np.array([]), end=np.array([]), direction=np.array([], dtype="U1")
        )
    table = nwbfile.trials.to_dataframe().sort_values("start_time")
    return Interval(
        start=table["start_time"].to_numpy(),
        end=table["stop_time"].to_numpy(),
        direction=table["direction"].to_numpy().astype("U"),
    )


def split_domain(domain: Interval) -> tuple[Interval, Interval, Interval]:
    r"""Chronological split. It is based on time because three of the eight sessions
    have no trials."""
    start, end = domain.start[0], domain.end[-1]
    a = start + TRAIN_FRACTION * (end - start)
    b = start + (TRAIN_FRACTION + VALID_FRACTION) * (end - start)
    return Interval(start, a), Interval(a, b), Interval(b, end)
