from collections.abc import Callable
from pathlib import Path
from typing import Literal, get_args

from torch_brain.data import Interval

from ._utils import get_processed_dir
from .dataset import Dataset
from .mixins import MultiChannelDatasetMixin

Split = Literal["train", "valid", "test"]
Generalization = Literal["user", "stage", "user_stage"]


class SalterMarshallEmg2pose2024(MultiChannelDatasetMixin, Dataset):
    """emg2pose: wrist surface EMG with hand joint angles from motion capture.

    193 participants wore a 16-channel EMG wristband on each wrist while performing 29
    stages (sets of prompted hand movements), for 370 hours in total. Each recording is one
    hand during one stage. The two hands were recorded at the same time, but are separate
    recordings.

    .. admonition:: Preprocessing

        To download and prepare this dataset, run

        .. code:: shell

            brainsets prepare salter_marshall_emg2pose_2024

        This downloads 431 GiB. Add ``--mini`` to only prepare the official sample (30
        recordings, 0.6 GB), which all belong to the ``"valid"`` split.

    .. admonition:: License

        The data is under `CC BY-NC-SA 4.0
        <https://github.com/facebookresearch/emg2pose/blob/main/LICENSE>`__: non-commercial
        use only, and adapted versions must be shared under the same terms.

    **Contents**

    - ``emg.signal``: EMG at 2 kHz, 16 channels. It is high-pass filtered at 40 Hz and
      scaled such that the noise floor has a standard deviation of 1. The sign of the left
      hand is already flipped, to match the right hand.
    - ``pose.joint_angles``: 20 joint angles in radians (names in ``joints.id``), upsampled
      from 60 Hz to 2 kHz.
    - ``pose_valid_intervals``: Where the joint angles are usable. They are all zero when
      the inverse kinematics solver failed.
    - ``session.stage``, ``session.side`` and ``session.moving_hand``: The stage is
      ``"unconstrained"`` for a hand that was not prompted to move.
    - ``session.band_placement_id``: Shared by all stages recorded without taking the
      wristbands off. This is what the paper calls a session.

    Some recordings have missing samples. These are NaN, and are not part of ``domain``.

    **Splits**

    These are the official ones. ``splits.generalization`` tells what is held out from the
    training set: ``"user"``, ``"stage"``, ``"user_stage"`` (both), or ``"none"`` for the
    training set itself. Note that the two hands of a recording can be in different splits.

    Args:
        root: Root directory for the dataset. Defaults to ``processed_dir`` from brainsets config.
        recording_ids: List of recording IDs to load.
        transform: Data transformation to apply.
        dirname: Subdirectory for the dataset. Defaults to ``"salter_marshall_emg2pose_2024"``.

    **References**

    Salter, S., Warren, R., Schlager, C., Spurr, A., Han, S., Bhasin, R., et al. (2024).
    emg2pose: A Large and Diverse Benchmark for Surface Electromyographic Hand Pose
    Estimation. NeurIPS 2024 Datasets and Benchmarks Track. https://arxiv.org/abs/2412.02725
    """

    # TODO: opening all 25k recordings goes over the usual limit on open files. For now,
    # pass `keep_files_open=False` or a subset of `recording_ids`.
    def __init__(
        self,
        root: str | None = None,
        recording_ids: list[str] | None = None,
        transform: Callable | None = None,
        dirname: str = "salter_marshall_emg2pose_2024",
        **kwargs,
    ):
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
        split: Split | None = None,
        generalization: Generalization | None = None,
        skip_invalid_pose: bool = True,
    ) -> dict[str, Interval]:
        """Returns a dictionary of sampling intervals for each recording.

        Args:
            split: One of ``"train"``, ``"valid"`` or ``"test"``. Recordings of other splits
                are left out. If ``None`` (default), all recordings are returned.
            generalization: Only keep the recordings of one generalization condition, e.g.
                ``"stage"`` for held-out stages of training users.
            skip_invalid_pose: Whether to leave out the times without usable joint angles.
                Defaults to ``True``, like in the official training and evaluation code.
        """
        if split is not None and split not in get_args(Split):
            raise ValueError(
                f"Invalid split '{split}'. Must be one of {get_args(Split)}."
            )
        if generalization is not None and generalization not in get_args(
            Generalization
        ):
            raise ValueError(
                f"Invalid generalization '{generalization}'. "
                f"Must be one of {get_args(Generalization)}."
            )

        intervals = {}
        for rid in self.recording_ids:
            data = self.get_recording(rid)
            if split is not None and data.splits.assignment != split:
                continue
            if (
                generalization is not None
                and data.splits.generalization != generalization
            ):
                continue
            domain = data.pose_valid_intervals if skip_invalid_pose else data.domain
            intervals[rid] = Interval(start=domain.start, end=domain.end)
        return intervals
