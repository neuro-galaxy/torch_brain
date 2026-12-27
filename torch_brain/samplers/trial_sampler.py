import warnings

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
        The epoch starts at 0 and advances by one each time the sampler is fully
        iterated over. Use :meth:`set_epoch` to set it explicitly, for example when
        resuming training or when stopping an epoch early.

    Args:
        sampling_intervals: Sampling intervals for each session.
            Each individual interval within the session's :class:`torch_brain.data.Interval`
            object is treated as one trial. Typically obtained from
            :meth:`~torch_brain.datasets.Dataset.get_sampling_intervals`.
        shuffle: If ``False`` (default), trials are yielded in the order they appear in
            :obj:`sampling_intervals`.
            If ``True``, trials are yielded in a randomly shuffled order.
        seed: Seed for shuffling when ``shuffle=True``. Each epoch uses
            ``seed + epoch``. If ``None`` (default), uses PyTorch's global RNG.
        generator: Deprecated (default ``None``). Use :obj:`seed` instead.
            Passing both :obj:`generator` and :obj:`seed` raises a :exc:`ValueError`.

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
        ...     seed=123,
        ... )
        >>> len(sampler)
        3
        >>> samples = list(sampler)
        >>> sampler.set_epoch(0)  # go back to the first epoch
        >>> list(sampler) == samples
        True
    """

    def __init__(
        self,
        *,
        sampling_intervals: dict[str, Interval],
        shuffle: bool = False,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ):
        if generator is not None and seed is not None:
            raise ValueError("generator and seed cannot both be set.")
        if generator is not None:
            warnings.warn(
                "The `generator` argument of `TrialSampler` is deprecated and "
                "will be removed in a future version. Pass `seed` instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        self.sampling_intervals = sampling_intervals
        self.shuffle = shuffle
        self.generator = generator
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        r"""Returns the total number of trials across all sessions."""
        return sum(len(intervals) for intervals in self.sampling_intervals.values())

    def set_epoch(self, epoch: int) -> None:
        r"""Sets the epoch, which determines the shuffled order along with :obj:`seed`.

        Has no effect on the order if ``shuffle=False`` or :obj:`seed` is ``None``,
        and raises a warning.

        Args:
            epoch: Epoch number.
        """
        if not self.shuffle or self.seed is None:
            warnings.warn(
                "`set_epoch()` has no effect on the order of the trials unless "
                "`shuffle=True` and `seed` is set.",
                stacklevel=2,
            )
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

        self.epoch += 1
