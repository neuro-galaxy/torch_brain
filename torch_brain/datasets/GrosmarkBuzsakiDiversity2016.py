from collections.abc import Callable
from pathlib import Path
from typing import Literal

from ._utils import get_processed_dir
from .dataset import Dataset
from .mixins import MultiChannelDatasetMixin, SpikingDatasetMixin


class GrosmarkBuzsakiDiversity2016(
    SpikingDatasetMixin, MultiChannelDatasetMixin, Dataset
):
    """
    Simultaneous LFP and sorted units from hippocampal CA1 of four rats running on a
    novel maze (8 sessions, 35 to 93 minutes each). Recorded with silicon probes in both
    hemispheres.

    .. admonition:: Preprocessing

        To download and prepare this dataset, run

        .. code:: shell

            brainsets prepare grosmark_buzsaki_diversity_2016

        This downloads 73 GB. The original recordings also have about 4 hours of rest
        and sleep before and after the maze, which are not extracted.

    **Contents**

    - ``lfp.signal``: 128 channels at 1250 Hz, as int16. Multiply by
      ``channels.volts_per_count`` to get volts.
    - ``channels``: hemisphere, shank, and ``bad`` for channels left out by the authors.
    - ``spikes`` and ``units``, with the putative ``cell_type``.
    - ``position``: ``xy`` and ``linear`` position in meters, at 39 Hz. NaN when missing.
    - ``run_intervals``: where ``position.linear`` is available.
    - ``trials``: laps and their direction. Empty for three of the sessions.

    **Splits.** The first 70% of each session is the ``train`` split, the next 10%
    ``valid``, and the last 20% ``test``. These are not official splits.

    **References**

    Grosmark, A. D., & Buzsáki, G. *Diversity in neural firing dynamics supports both
    rigid and learned hippocampal sequences.* Science 351, 1440-1443 (2016).
    Dataset: `Dandiset 000044 <https://dandiarchive.org/dandiset/000044/0.261106.0236>`__
    (CC-BY-4.0).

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
        dirname: str = "grosmark_buzsaki_diversity_2016",
        **kwargs,
    ):
        if root is None:
            root = get_processed_dir()
        super().__init__(
            dataset_dir=Path(root) / dirname,
            recording_ids=recording_ids,
            transform=transform,
            namespace_attributes=[
                "session.id",
                "subject.id",
                "units.id",
                "channels.id",
            ],
            **kwargs,
        )

        self.spiking_dataset_mixin_uniquify_unit_ids = True

    def get_sampling_intervals(
        self,
        split: Literal["train", "valid", "test"] | None = None,
        runs_only: bool = False,
    ):
        r"""
        Args:
            split: Which split to return. Defaults to the full recordings.
            runs_only: Only keep the times where the linearized position is available.
        """
        if split not in (None, "train", "valid", "test"):
            raise ValueError(f"Invalid split {split!r}")
        domain_key = "domain" if split is None else f"{split}_domain"
        ans = {}
        for rid in self.recording_ids:
            rec = self.get_recording(rid)
            intervals = getattr(rec, domain_key)
            ans[rid] = intervals & rec.run_intervals if runs_only else intervals
        return ans
