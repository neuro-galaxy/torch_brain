from collections.abc import Callable
from pathlib import Path
from typing import Literal, get_args

import numpy as np

from torch_brain.data import Interval

from ._utils import get_processed_dir
from .dataset import Dataset
from .mixins import MultiChannelDatasetMixin

Split = Literal["train", "valid", "test"]
SplitType = Literal["cbramod", "eeg_fm_bench"]

SPLIT_SUBJECTS = {
    "cbramod": {
        "train": range(1, 71),
        "valid": range(71, 90),
        "test": range(90, 110),
    },
    "eeg_fm_bench": {
        "train": range(1, 70),
        "valid": range(70, 89),
        "test": range(89, 110),
    },
}
IMAGERY_RUNS = [4, 6, 8, 10, 12, 14]
WINDOW_LENGTH = 4.0  # in seconds


class PhysioNetMI2009(MultiChannelDatasetMixin, Dataset):
    """The EEG Motor Movement/Imagery Dataset (EEGMMIDB) from PhysioNet.

    Also known as PhysioNet-MI, this is 64-channel EEG of real and imagined fist and feet
    movements. It has 109 subjects with 14 runs each. Each run is a separate recording,
    e.g. ``S001R04`` is run 4 of subject 1.

    .. admonition:: Preprocessing

        To download and prepare this dataset, run

        .. code:: shell

            brainsets prepare physionet_mi_2009

    **Data contents**

    - ``eeg.signal``: EEG in volts. The sampling rate is 160 Hz, except for runs 3-14 of
      subjects 88, 92 and 100, which are at 128 Hz.
    - ``channels.id``: Electrode names in the 10-10 system.
    - ``trials``: Trials of ~4.1 s, with ``trials.movement`` being one of ``"left_fist"``,
      ``"right_fist"``, ``"both_fists"``, ``"both_feet"`` or ``"rest"``.
    - ``run.task``: ``"MOTOR_IMAGERY"``, ``"MOTOR_EXECUTION"``, ``"REST_EYES_OPEN"`` or
      ``"REST_EYES_CLOSED"``.

    **Splits**

    The splits are for the benchmark used in papers: classifying which of the 4 movements a
    subject is imagining, on subjects not seen in training. With a ``split``
    and ``split_type``, only the imagined movement runs of its subjects are loaded, and the
    sampling intervals are the first 4 s of each movement trial.

    For anything else (e.g. real movements, or the eyes open/closed runs), leave both
    as ``None`` and choose your own ``recording_ids``.

    These are the subjects in each split:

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
        recording_ids: List of recording IDs to load. Defaults to all recordings of
            ``split``. If both are given, these must be a part of ``split``.
        transform: Data transformation to apply.
        split: One of ``"train"``, ``"valid"`` or ``"test"``, see above. If ``None``
            (default), all runs and trials are available.
        split_type: One of ``"cbramod"`` or ``"eeg_fm_bench"``, see above. Must be given
            together with ``split``. Defaults to ``None``.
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
        split: Split | None = None,
        split_type: SplitType | None = None,
        dirname: str = "physionet_mi_2009",
        **kwargs,
    ):
        if (split is None) != (split_type is None):
            raise ValueError("`split` and `split_type` must be given together.")
        if split_type is not None and split_type not in get_args(SplitType):
            raise ValueError(
                f"Invalid split_type '{split_type}'. Must be one of {get_args(SplitType)}."
            )
        if split is not None and split not in get_args(Split):
            raise ValueError(
                f"Invalid split '{split}'. Must be one of {get_args(Split)}."
            )
        self.split = split
        self.split_type = split_type

        if split is not None:
            split_ids = [
                f"S{subject:03d}R{run:02d}"
                for subject in SPLIT_SUBJECTS[split_type][split]
                for run in IMAGERY_RUNS
            ]
            if recording_ids is None:
                recording_ids = split_ids
            elif extra_ids := sorted(set(recording_ids) - set(split_ids)):
                raise ValueError(
                    f"These recording_ids are not in the '{split}' split: {extra_ids}"
                )

        if root is None:
            root = get_processed_dir()

        super().__init__(
            dataset_dir=Path(root) / dirname,
            recording_ids=recording_ids,
            transform=transform,
            namespace_attributes=["run.id", "subject.id", "channels.id"],
            **kwargs,
        )

    def get_sampling_intervals(self) -> dict[str, Interval]:
        """Returns the sampling intervals of each recording.

        Returns:
            Dictionary mapping recording IDs to intervals. If the dataset has a ``split``,
            there is one interval per imagined movement trial, covering its first 4 s.
            Otherwise, the intervals cover the entire domain of each recording.
        """
        if self.split is None:
            return super().get_sampling_intervals()

        return {
            rid: _movement_windows(self.get_recording(rid).trials)
            for rid in self.recording_ids
        }


def _movement_windows(trials: Interval) -> Interval:
    # The last trial of S104R08 is cut short, so it has no full window
    is_complete = np.round(trials.end - trials.start, 2) >= WINDOW_LENGTH
    windows = trials.select_by_mask(is_complete & (trials.movement != "rest"))
    windows.end = windows.start + WINDOW_LENGTH
    return windows
