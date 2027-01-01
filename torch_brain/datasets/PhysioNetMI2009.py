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

    Also known as PhysioNet-MI, this dataset contains 64-channel EEG from 109
    subjects performing real and imagined movements of the fists and feet.
    Each subject did 14 runs. Each run is a separate recording, e.g. ``S001R04``
    is run 4 of subject 1.

    .. admonition:: Preprocessing

        To download and prepare this dataset, run

        .. code:: shell

            brainsets prepare physionet_mi_2009

    **Data contents**

    Runs 1 and 2 of each subject are baselines with eyes open and eyes closed,
    respectively. In runs 3-14, movement trials alternate with rest trials. Subjects
    perform the movements in odd-numbered runs and imagine them in even-numbered runs.

    .. list-table::
        :header-rows: 1

        * - Attribute
          - Description
        * - ``eeg.signal``
          - EEG in volts, sampled at 160 Hz except for runs 3-14 of subjects 88, 92
            and 100, which are sampled at 128 Hz.
        * - ``channels.id``
          - Electrode names in the 10-10 system.
        * - ``trials.movement``
          - One of ``"left_fist"``, ``"right_fist"``, ``"both_fists"``,
            ``"both_feet"`` or ``"rest"``. Movement trials last ~4.1 s (~5.1 s in the
            128 Hz recordings).
        * - ``run.task``
          - One of ``"MOTOR_IMAGERY"``, ``"MOTOR_EXECUTION"``, ``"REST_EYES_OPEN"``
            or ``"REST_EYES_CLOSED"``.

    **Splits**

    `CBraMod <https://arxiv.org/abs/2412.07236>`_ and
    `EEG-FM-Bench <https://arxiv.org/abs/2508.17742>`_ use this dataset to
    classify which of the 4 movements a subject is imagining. They evaluate
    on subjects held out from training. The CBraMod split is the most common
    one in recent papers.

    To load the training set from CBraMod, use

    .. code:: python

        dataset = PhysioNetMI2009(split_type="cbramod", split="train")

    With a split, the dataset contains only the imagined movement runs
    (4, 6, 8, 10, 12 and 14) of these subjects:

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

    The 4 s windows are part of the benchmark. Following the code of both papers,
    :meth:`get_sampling_intervals` returns the first 4 s of each movement trial.
    Each interval is already one window, so use them with
    :class:`~torch_brain.samplers.TrialSampler`. Rest trials are not included, but
    you can still access them with :meth:`get_recording` or by slicing the recording.

    With ``split_type`` and ``split`` set to ``None``, all runs are available,
    including real movements and the eyes open and closed baselines. The sampling
    intervals then cover the full recordings.

    For different windows (e.g. 2 s long, or starting before the cue), you can either:

    - Leave both arguments as ``None``, choose subjects and runs with
      ``recording_ids``, and pass your own intervals to the sampler. You can
      build them from the ``trials`` of each recording.
    - Subclass ``PhysioNetMI2009`` and override :meth:`get_sampling_intervals`.
      This keeps the subjects and runs of the split.

    Args:
        root: Root directory for the dataset. Defaults to ``processed_dir``
            from the brainsets config.
        recording_ids: List of recording IDs to load. Defaults to all recordings
            in the split, or all recordings in the dataset if no split is given.
            If a split is given, all IDs must belong to it.
        transform: Transform to apply to each sample. Defaults to ``None``.
        split_type: One of ``"cbramod"`` or ``"eeg_fm_bench"``. Must be given
            together with ``split``. Defaults to ``None``.
        split: One of ``"train"``, ``"valid"`` or ``"test"``. Defaults to ``None``.
        dirname: Subdirectory for the dataset. Defaults to ``"physionet_mi_2009"``.

    **References**

    Schalk, G. (2009). EEG Motor Movement/Imagery Dataset. PhysioNet.
    https://doi.org/10.13026/C28G6P

    Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R.
    (2004). BCI2000: a general-purpose brain-computer interface (BCI) system.
    IEEE Transactions on Biomedical Engineering, 51(6), 1034-1043.
    https://doi.org/10.1109/TBME.2004.827072
    """

    def __init__(
        self,
        root: str | None = None,
        recording_ids: list[str] | None = None,
        transform: Callable | None = None,
        split_type: SplitType | None = None,
        split: Split | None = None,
        dirname: str = "physionet_mi_2009",
        **kwargs,
    ):
        if (split is None) != (split_type is None):
            raise ValueError("`split_type` and `split` must be given together.")
        if split_type is not None and split_type not in get_args(SplitType):
            raise ValueError(
                f"Invalid split_type '{split_type}'. Must be one of {get_args(SplitType)}."
            )
        if split is not None and split not in get_args(Split):
            raise ValueError(
                f"Invalid split '{split}'. Must be one of {get_args(Split)}."
            )
        self.split_type = split_type
        self.split = split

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
        """Returns the sampling intervals for each recording.

        Returns:
            A dictionary mapping recording IDs to intervals. With a split,
            each interval covers the first 4 s of an imagined movement trial.
            Rest trials and trials shorter than 4 s are excluded. Without a
            split, the intervals cover the full recordings.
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
