from collections.abc import Callable
from pathlib import Path
from typing import Literal, get_args

import numpy as np

from torch_brain.data import Interval

from ._utils import get_processed_dir
from .dataset import Dataset
from .mixins import MultiChannelDatasetMixin

SplitType = Literal["cbramod", "eeg_fm_bench"]

# (first, last) subject of each split, both included
SPLIT_SUBJECTS = {
    "cbramod": {"train": (1, 70), "valid": (71, 89), "test": (90, 109)},
    "eeg_fm_bench": {"train": (1, 69), "valid": (70, 88), "test": (89, 109)},
}


class PhysioNetMI2009(MultiChannelDatasetMixin, Dataset):
    """PhysioNet-MI: real and imagined fist and feet movements, with 64-channel EEG.

    This is the EEG Motor Movement/Imagery Dataset (EEGMMIDB) from PhysioNet. It has 109
    subjects with 14 runs each. Each run is a separate recording, e.g. ``S001R04`` is
    run 4 of subject 1.

    .. admonition:: Preprocessing

        To download and prepare this dataset, run

        .. code:: shell

            brainsets prepare physionet_mi_2009

    **Contents**

    - ``eeg.signal``: EEG in volts. The sampling rate is 160 Hz, except for runs 3-14 of
      subjects 88, 92 and 100, which are at 128 Hz.
    - ``channels.id``: Electrode names in the 10-10 system.
    - ``trials``: Trials of ~4.1 s, with ``trials.movement`` being one of ``"left_fist"``,
      ``"right_fist"``, ``"both_fists"``, ``"both_feet"`` or ``"rest"``.
    - ``session.task``: ``"MOTOR_IMAGERY"``, ``"MOTOR_EXECUTION"``, ``"REST_EYES_OPEN"`` or
      ``"REST_EYES_CLOSED"``.

    **Splits**

    All splits are across subjects, and contain the imagined movement trials (4 classes).
    Rest trials and real movements are not part of any split.

    .. list-table::
        :header-rows: 1

        * - ``split_type``
          - Train
          - Valid
          - Test
        * - ``"cbramod"``
          - 1-70
          - 71-89
          - 90-109
        * - ``"eeg_fm_bench"``
          - 1-69
          - 70-88
          - 89-109

    ``"cbramod"`` is from `CBraMod <https://arxiv.org/abs/2412.07236>`_, and is the most
    common split in recent papers. ``"eeg_fm_bench"`` is from
    `EEG-FM-Bench <https://arxiv.org/abs/2508.17742>`_.

    Args:
        root: Root directory for the dataset. Defaults to ``processed_dir`` from brainsets config.
        recording_ids: List of recording IDs to load. Defaults to all recordings.
        transform: Data transformation to apply.
        split_type: Which split to use, see above. Defaults to ``"cbramod"``.
        dirname: Subdirectory for the dataset. Defaults to ``"physionet_mi_2009"``.

    **References**

    Schalk, G. (2009). EEG Motor Movement/Imagery Dataset. PhysioNet.
    https://doi.org/10.13026/C28G6P

    Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004).
    BCI2000: a general-purpose brain-computer interface (BCI) system. IEEE Transactions on
    Biomedical Engineering, 51(6), 1034-1043. https://doi.org/10.1109/TBME.2004.827072
    """

    def __init__(
        self,
        root: str | None = None,
        recording_ids: list[str] | None = None,
        transform: Callable | None = None,
        split_type: SplitType = "cbramod",
        dirname: str = "physionet_mi_2009",
        **kwargs,
    ):
        if split_type not in get_args(SplitType):
            raise ValueError(
                f"Invalid split_type '{split_type}'. Must be one of {get_args(SplitType)}."
            )
        self.split_type = split_type

        if root is None:
            root = get_processed_dir()

        super().__init__(
            dataset_dir=Path(root) / dirname,
            recording_ids=recording_ids,
            transform=transform,
            namespace_attributes=["session.id", "subject.id", "channels.id"],
            **kwargs,
        )

    def get_sampling_intervals(
        self,
        split: Literal["train", "valid", "test"] | None = None,
    ) -> dict[str, Interval]:
        """Returns the sampling intervals of each recording.

        Args:
            split: If given, only the trials of this split are returned, with one interval
                per trial. If ``None`` (default), the entire domain of each recording is
                returned.

        Returns:
            Dictionary mapping recording IDs to intervals. Recordings that are not part of
            the split are left out.
        """
        if split is None:
            return super().get_sampling_intervals()

        if split not in ("train", "valid", "test"):
            raise ValueError(
                f"Invalid split '{split}'. Must be one of 'train', 'valid' or 'test'."
            )

        first, last = SPLIT_SUBJECTS[self.split_type][split]
        intervals = {}
        for rid in self.recording_ids:
            rec = self.get_recording(rid)
            subject = int(rec.subject.id.removeprefix("S"))
            if first <= subject <= last and rec.session.task == "MOTOR_IMAGERY":
                intervals[rid] = _movement_trials(rec.trials)
        return intervals


def _movement_trials(trials: Interval) -> Interval:
    # The last trial of S104R08 is cut short. The papers use 4 s windows, so they drop it.
    is_complete = np.round(trials.end - trials.start, 2) >= 4.0
    return trials.select_by_mask(is_complete & (trials.movement != "rest"))
