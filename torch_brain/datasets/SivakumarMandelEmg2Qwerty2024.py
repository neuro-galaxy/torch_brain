from collections.abc import Callable
from pathlib import Path
from typing import Literal, get_args

import numpy as np

from torch_brain.data import Interval

from ._utils import get_processed_dir
from .dataset import Dataset
from .mixins import MultiChannelDatasetMixin

Split = Literal["train", "valid", "test"]
SplitType = Literal["generic", "personalized"]


class SivakumarMandelEmg2Qwerty2024(MultiChannelDatasetMixin, Dataset):
    """emg2qwerty: surface EMG from both wrists of 108 participants while they type
    prompted text on a QWERTY keyboard. Contains 1135 sessions, 346 hours in total.

    .. admonition:: Preprocessing

        To download and prepare this dataset, run

        .. code:: shell

            brainsets prepare sivakumar_mandel_emg2qwerty_2024

        This downloads a 308 GB archive, even if only a single session is selected with
        ``-s``. To only get the first few sessions, use ``--max-sessions``.

    .. admonition:: License

        The dataset is licensed under
        `CC BY-NC-SA 4.0 <https://github.com/facebookresearch/emg2qwerty/blob/main/LICENSE>`_,
        which does not allow commercial use. Processed files can only be shared under the
        same license.

    **Contents**

    - ``emg.signal``: 32 EMG channels at 2 kHz, high-pass filtered at 40 Hz by the
      authors. The authors do not specify the unit.
    - ``channels``: ``id``, ``side`` (``"left"`` or ``"right"``) and ``electrode`` (0 to
      15). The same electrode index is at the same anatomical position on both wrists, but
      with reversed polarity.
    - ``keystrokes``: Key presses from the keylogger, with ``release`` times. ``key`` is
      either a character or a special key such as ``"Key.space"``. Keys that were pressed
      outside of the text prompts are not included.
    - ``prompts``: Interval and ``text`` of each prompt. Participants make typos, so the
      typed text does not always match the prompt.

    **Splits**

    These are the official splits, where each session belongs to a single split.

    - ``"generic"``: Generalization to new participants. Train and valid are different
      sessions of the same participants, test has 8 held-out participants.
    - ``"personalized"``: Train, valid and test are different sessions of the 8 held-out
      participants. The official benchmark trains one model for each participant, use
      ``recording_ids`` to select one.

    The test split is the same for both.

    Args:
        root: Root directory for the dataset. Defaults to ``processed_dir`` from brainsets config.
        recording_ids: List of recording IDs to load.
        transform: Data transformation to apply.
        split_type: Which benchmark to use the splits of, see above. Defaults to ``"generic"``.
        dirname: Subdirectory for the dataset. Defaults to ``"sivakumar_mandel_emg2qwerty_2024"``.

    **References**

    Sivakumar, V., Seely, J., Du, A., Bittner, S. R., Berenzweig, A., Bolarinwa, A.,
    Gramfort, A., & Mandel, M. I. (2024). emg2qwerty: A Large Dataset with Baselines for
    Touch Typing using Surface Electromyography. Advances in Neural Information Processing
    Systems, 37. https://arxiv.org/abs/2410.20081
    """

    def __init__(
        self,
        root: str | None = None,
        recording_ids: list[str] | None = None,
        transform: Callable | None = None,
        split_type: SplitType = "generic",
        dirname: str = "sivakumar_mandel_emg2qwerty_2024",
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

    def get_sampling_intervals(self, split: Split | None = None) -> dict[str, Interval]:
        """Returns the sampling intervals of each recording.

        Args:
            split: One of ``"train"``, ``"valid"`` or ``"test"``. If ``None`` (default),
                all recordings are included.

        Returns:
            Dictionary mapping recording IDs to intervals. If ``split`` is given, only
            recordings of that split are included, from the start of the first prompt to
            the end of the last one. Otherwise, the intervals cover the entire domain of
            each recording, which includes setup time without any keystrokes.
        """
        if split is None:
            return super().get_sampling_intervals()

        if split not in get_args(Split):
            raise ValueError(
                f"Invalid split '{split}'. Must be one of {get_args(Split)}."
            )

        intervals = {}
        for rid in self.recording_ids:
            data = self.get_recording(rid)
            if getattr(data.splits, f"{self.split_type}_assignment") == split:
                intervals[rid] = Interval(
                    start=np.array([data.prompts.start[0]]),
                    end=np.array([data.prompts.end[-1]]),
                )
        return intervals
