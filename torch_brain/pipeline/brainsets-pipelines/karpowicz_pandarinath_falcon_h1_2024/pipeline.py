# /// brainset-pipeline
# python-version = "3.11"
# dependencies = ["dandi>=0.85,<1"]
# ///
"""FALCON H1 (Karpowicz et al., NeurIPS 2024 Datasets & Benchmarks): a human participant
with tetraplegia (Pitt BCI) attempting 7-DoF reach and grasp in open loop; 176
threshold-crossing channels from motor cortex, 7-D kinematic velocity as decoding target.
Session dates in the files are shifted for de-identification and are kept as given.
"""

import datetime
import re
from typing import Any

import numpy as np
from pynwb import NWBFile

from torch_brain.data import (
    ArrayDict,
    DeviceDescription,
    Interval,
    RegularTimeSeries,
    SessionDescription,
    SubjectDescription,
)
from torch_brain.pipeline.dandi import DandiPipeline
from torch_brain.utils.nwb import convert_units

FALCON_SPLITS = ("held_in_calib", "held_in_minival", "held_out_calib")
KINEMATIC_DIMS = ("tx", "ty", "tz", "rx", "g1", "g2", "g3")


class Pipeline(DandiPipeline):
    brainset_id = "karpowicz_pandarinath_falcon_h1_2024"
    dandiset_id = "DANDI:000954/0.261228.1506"
    derived_version = "1.0.0"
    description = (
        "FALCON H1: threshold crossings from 176 motor-cortex channels "
        "of a human participant with tetraplegia attempting 7-DoF reach and grasp in "
        "open loop, with 7-D kinematic velocity as the decoding target. Held-in "
        "sessions are for training; held-out sessions are later recording days, "
        "released as small calibration sets for few-shot adaptation. Dates are shifted "
        "for de-identification."
    )

    @classmethod
    def get_session_id(cls, path: str) -> str:
        split, stamp = parse_filename(path)
        return f"human_pitt_{stamp}_{split}"

    @classmethod
    def get_manifest_id(cls, path: str) -> str:
        split, stamp = parse_filename(path)
        return f"{split}_{stamp}"

    def extract(self, nwbfile: NWBFile, path: str) -> dict[str, Any]:
        split, stamp = parse_filename(path)

        # H1 units are threshold-crossing channels without an electrodes table
        spikes, units = convert_units(nwbfile)
        units.id = np.array([f"chan{i:03d}" for i in range(len(units))], dtype="S")

        # FALCON stores the sampling period (0.02 s) in the `rate` field, which
        # convert_timeseries refuses
        vel = nwbfile.acquisition["OpenLoopKinematicsVelocity"]
        pos = nwbfile.acquisition["OpenLoopKinematics"]
        period = float(vel.rate)
        timestamps = (
            float(vel.starting_time or 0.0) + np.arange(vel.data.shape[0]) * period
        )
        kinematics = RegularTimeSeries(
            sampling_rate=1.0 / period,
            pos=pos.data[:].astype(np.float32),
            vel=vel.data[:].astype(np.float32),
            domain_start=timestamps[0],
        )
        eval_mask = nwbfile.acquisition["eval_mask"].data[:].astype(bool)
        trial_num = nwbfile.acquisition["TrialNum"].data[:]

        return dict(
            # the subject id in the files also has the split
            subject=SubjectDescription(id="human_pitt", species="HOMO_SAPIENS"),
            session=SessionDescription(
                id=self.get_session_id(path),
                recording_date=datetime.datetime.strptime(stamp, "%Y%m%dT%H%M%S"),
                task="REACHING",
            ),
            device=DeviceDescription(
                id=f"human_pitt_{stamp[:8]}",
                recording_tech="UTAH_ARRAY_THRESHOLD_CROSSINGS",
            ),
            spikes=spikes,
            units=units,
            kinematics=kinematics,
            kinematic_dims=ArrayDict(name=np.array(KINEMATIC_DIMS, dtype="S")),
            trials=trials_from_numbers(trial_num, timestamps),
            falcon_eval_intervals=mask_to_interval(eval_mask, timestamps),
            falcon_split=split,
            domain=kinematics.domain,
            **get_split_domains(kinematics.domain, split),
        )


def parse_filename(path: str) -> tuple[str, str]:
    r"""``sub-HumanPitt-held-in-calib_ses-19250108T110520.nwb`` ->
    ``("held_in_calib", "19250108T110520")``."""
    name = path.split("/")[-1]
    m = re.search(
        r"sub-[^-_]+-(held-(?:in|out))-(calib|minival)_ses-(\d{8}T\d{6})", name
    )
    if m is None:
        raise ValueError(f"Unexpected FALCON file name: {name}")
    split = f"{m.group(1).replace('-', '_')}_{m.group(2)}"
    assert split in FALCON_SPLITS, split
    return split, m.group(3)


def mask_to_interval(mask: np.ndarray, timestamps: np.ndarray) -> Interval:
    r"""Convert a per-sample boolean mask to an :obj:`Interval`. Each run of ``True``
    samples ``i..j`` becomes ``[timestamps[i] - dt/2, timestamps[j] + dt/2)``, so masked
    samples fall inside and unmasked samples outside, with half a sample of margin
    against floating-point error."""
    if len(mask) != len(timestamps):
        raise ValueError(
            f"mask has {len(mask)} samples but timestamps has {len(timestamps)}"
        )
    if not mask.any():
        return Interval(start=np.array([]), end=np.array([]))
    dt = np.median(np.diff(timestamps))
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    first, last = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return Interval(start=timestamps[first] - dt / 2, end=timestamps[last] + dt / 2)


def trials_from_numbers(trial_num: np.ndarray, timestamps: np.ndarray) -> Interval:
    r"""H1 has no trials table; trial boundaries come from the per-sample trial number.
    Consecutive trials share one boundary value, so they abut exactly and the result is
    disjoint (computing ``timestamps[c - 1] + dt/2`` and ``timestamps[c] - dt/2``
    separately can make them overlap by floating-point error)."""
    dt = np.median(np.diff(timestamps))
    change = np.flatnonzero(np.diff(trial_num) != 0) + 1
    bounds = np.concatenate(
        [
            [timestamps[0] - dt / 2],
            timestamps[change] - dt / 2,
            [timestamps[-1] + dt / 2],
        ]
    )
    return Interval(
        start=bounds[:-1],
        end=bounds[1:],
        number=trial_num[np.concatenate([[0], change])].astype(np.int64),
    )


def get_split_domains(domain: Interval, split: str) -> dict[str, Interval]:
    r"""Held-in calibration -> train, held-in minival -> valid. Held-out calibration
    files are few-shot calibration data for later sessions (FALCON's evaluation data
    for them is private), so they get no train/valid/test domain; select them by
    ``falcon_split``."""
    empty = Interval(start=np.array([]), end=np.array([]))
    return {
        "train_domain": domain if split == "held_in_calib" else empty,
        "valid_domain": domain if split == "held_in_minival" else empty,
        "test_domain": empty,
    }
