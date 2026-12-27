import torch

from torch_brain.data import Interval
from torch_brain.datasets import DatasetIndex


class TrialSampler(torch.utils.data.Sampler[DatasetIndex]):
    r"""Samples complete trial intervals without windowing.

    Unlike :class:`RandomFixedWindowSampler` and :class:`SequentialFixedWindowSampler`,
    which slice continuous recordings into fixed-length windows, :class:`TrialSampler`
    treats each individual interval in :obj:`sampling_intervals` as a complete trial and
    yields one :class:`~torch_brain.datasets.DatasetIndex` per trial. This is suited for
    trial-based experimental paradigms where each trial has a well-defined start and end
    time that should be preserved.

    .. note::
        When :obj:`seed` is given, call :meth:`set_epoch` before each epoch. Otherwise,
        every epoch yields the same shuffled order.

    Args:
        sampling_intervals: Sampling intervals for each session.
            Each individual interval within the session's :class:`torch_brain.data.Interval`
            object is treated as one trial. Typically obtained from
            :meth:`~torch_brain.datasets.Dataset.get_sampling_intervals`.
        shuffle: If ``False`` (default), trials are yielded in the order they appear in
            :obj:`sampling_intervals`.
            If ``True``, trials are yielded in a randomly shuffled order.
        generator: Optional RNG used when
            :obj:`shuffle=True`. If ``None`` (default), uses the default global PyTorch generator.
        seed: Optional RNG seed (default ``None``). If set, the shuffle
            depends only on :obj:`seed` and the epoch given to :meth:`set_epoch`.
            Cannot be combined with :obj:`generator`.

    Example

    .. code-block:: pycon

        >>> from torch_brain.data import Interval
        >>> from torch_brain.samplers import TrialSampler

        >>> sampling_intervals = {
        ...     "session_1": Interval(
        ...         start=[0., 5., 10.],
        ...         end=[2., 8., 15.],
        ...     ),
        ... }
        >>> sampler = TrialSampler(
        ...     sampling_intervals=sampling_intervals,
        ...     shuffle=True,
        ... )
        >>> len(sampler)
        3
    """

    def __init__(
        self,
        *,
        sampling_intervals: dict[str, Interval],
        shuffle: bool = False,
        generator: torch.Generator | None = None,
        seed: int | None = None,
    ):
        if generator is not None and seed is not None:
            raise ValueError("generator and seed cannot both be set.")

        self.sampling_intervals = sampling_intervals
        self.shuffle = shuffle
        self.generator = generator
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        r"""Returns the total number of trials across all sessions."""
        return sum(len(intervals) for intervals in self.sampling_intervals.values())

    def set_epoch(self, epoch: int) -> None:
        r"""Sets the epoch used, along with :obj:`seed`, to seed the RNG.

        Has no effect if :obj:`seed` is ``None``.

        Args:
            epoch: Epoch number.
        """
        self.epoch = epoch

    def _get_generator(self) -> torch.Generator | None:
        if self.seed is None:
            return self.generator
        return torch.Generator().manual_seed(self.seed + self.epoch)

    def __iter__(self):
        r"""Yields one :class:`~torch_brain.datasets.DatasetIndex` per trial, optionally shuffled."""
        indices = [
            DatasetIndex(session_id, start, end)
            for session_id, intervals in self.sampling_intervals.items()
            for start, end in zip(intervals.start, intervals.end, strict=True)
        ]

        if self.shuffle:
            generator = self._get_generator()
            for idx in torch.randperm(len(indices), generator=generator):
                yield indices[idx]
        else:
            yield from indices
