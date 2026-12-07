from collections.abc import Callable
from pathlib import Path
from typing import Literal

from ._utils import get_processed_dir
from .dataset import Dataset
from .mixins import SpikingDatasetMixin


class PeiPandarinathNLB2021(SpikingDatasetMixin, Dataset):
    """
    Small, curated spiking neural activity dataset from the Neural Latents Benchmark
    2021 (NLB'21).

    .. admonition:: Preprocessing

        To download and prepare this dataset, run

        .. code:: shell

            brainsets prepare pei_pandarinath_nlb_2021

    **Tasks:** Center-Out Reaching

    **Brain Regions:** M1, PMd

    **Dataset Statistics**

    - **Subjects:** 1
    - **Total Sessions:** 1, stored as 2 recordings (train and test trials)
    - **Total Units:** 142 (107 in both recordings; 35 held-out units in the 
      train recording only)
    - **Events:** ~0.2M spikes, ~0.3M behavioral timestamps (behavior in the
      train recording only)

    **References**

    Churchland M. M., Cunningham J. P., Kaufman M. T., Ryu S. I. & Shenoy, K. V.
    *Cortical preparatory activity: Representation of movement or first cog in a dynamical machine?*
    `Neuron <https://doi.org/10.1016/j.neuron.2010.09.015>`_.
    Dataset: `Dandiset 000140 <https://doi.org/10.48324/dandi.000140/0.220113.0408>`_.

    Args:
        root: Root directory for the dataset. Defaults to ``processed_dir`` from brainsets config.
        recording_ids: List of recording IDs to load.
        transform: Data transformation to apply.
        dirname: Subdirectory for the dataset. Defaults to "pei_pandarinath_nlb_2021".                
    """

    def __init__(
        self,
        root: str | None = None,
        recording_ids: list[str] | None = None,
        transform: Callable | None = None,
        dirname: str = "pei_pandarinath_nlb_2021",
        **kwargs,
    ):
        if root is None:
            root = get_processed_dir()
        super().__init__(
            dataset_dir=Path(root) / dirname,
            recording_ids=recording_ids,
            transform=transform,
            namespace_attributes=["session.id", "units.id"],
            **kwargs,
        )

        self.spiking_dataset_mixin_uniquify_unit_ids = True

    def get_sampling_intervals(
        self,
        split: Literal["train", "valid", "test"] | None = None,
    ):
        domain_key = "domain" if split is None else f"{split}_domain"
        return {
            rid: getattr(self.get_recording(rid), domain_key)
            for rid in self.recording_ids
        }
