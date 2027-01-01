from collections.abc import Callable
from pathlib import Path
from typing import Literal

from ._utils import get_processed_dir
from .dataset import Dataset
from .mixins import MultiChannelDatasetMixin


class PizzolatoAtzoriNinapro2017(MultiChannelDatasetMixin, Dataset):
    """
    Ninapro DB5: surface EMG, accelerometer and data glove recordings of 10 participants
    repeating 52 hand movements, 6 times each (30 recordings, 8.8 hours).

    .. admonition:: Preprocessing

        To download and prepare this dataset (0.2 GB), run

        .. code:: shell

            brainsets prepare pizzolato_atzori_ninapro_db5_2017

    .. admonition:: License

        The data is under `CC BY-ND 4.0 <https://creativecommons.org/licenses/by-nd/4.0/>`__,
        which does not allow sharing modified versions, including the processed files.

    **Contents.** There is one recording per participant and exercise. All signals are
    sampled at 200 Hz.

    - ``emg.signal``: 16 channels from two Myo armbands, in arbitrary units.
    - ``accelerometer.acc``: 3 axes, from the armband closer to the elbow.
    - ``glove.sensors``: 22 CyberGlove sensors. They are not calibrated, so they are not
      joint angles.
    - ``movements``: one interval per repetition, with the ``movement`` (1 to 52) and
      ``repetition`` (1 to 6). The times were corrected by the authors to match the actual
      movements. Rest is not included.
    - ``prompts``: same, but with the times at which the movements were shown.

    **Splits.** By repetition: 1, 3, 4, 6 for ``train``, 2 for ``valid`` and 5 for ``test``.
    All participants are in all splits. For generalization to new participants, use
    ``recording_ids`` instead.

    .. warning::

        The repetitions of a movement were recorded one after the other, so signals from
        the same period look alike whatever the movement is. With these splits, the rest
        *before* a movement is enough to predict it well above chance.

    **References**

    Pizzolato, S., Tagliapietra, L., Cognolato, M., Reggiani, M., Müller, H., & Atzori, M.
    *Comparison of six electromyography acquisition setups on hand movement classification
    tasks.* PLoS ONE 12(10) (2017).
    Dataset: `Zenodo <https://zenodo.org/records/1000116>`__.

    Args:
        root: Root directory for the dataset. Defaults to ``processed_dir`` from brainsets config.
        recording_ids: List of recording IDs to load.
        transform: Data transformation to apply.
        dirname: Subdirectory for the dataset.
    """

    def __init__(
        self,
        root: str | None = None,
        recording_ids: list[str] | None = None,
        transform: Callable | None = None,
        dirname: str = "pizzolato_atzori_ninapro_db5_2017",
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
        self, split: Literal["train", "valid", "test"] | None = None
    ):
        r"""The splits have one interval per repetition of a movement. ``None`` returns
        the full recordings, including rest."""
        if split not in (None, "train", "valid", "test"):
            raise ValueError(f"Invalid split {split!r}")
        domain_key = "domain" if split is None else f"{split}_domain"
        return {
            rid: getattr(self.get_recording(rid), domain_key)
            for rid in self.recording_ids
        }
