import logging
import math
import warnings
from functools import cached_property

import torch

from torch_brain.data import Interval
from torch_brain.datasets import DatasetIndex


class RandomFixedWindowSampler(torch.utils.data.Sampler[DatasetIndex]):
    r"""Samples fixed-length windows randomly from a collection of time intervals.

    Given the :obj:`sampling_intervals` dictionary mapping session IDs to
    :class:`torch_brain.data.Interval` objects, this sampler produces
    :class:`~torch_brain.datasets.DatasetIndex` objects for indexing a
    :class:`~torch_brain.datasets.Dataset`. Each pass over
    the sampler (an epoch) applies a new random temporal jitter and re-shuffles the
    windows, so every epoch explores slightly different positions within each interval.

    In one epoch, the number of samples generated from a single contiguous interval
    of length :math:`L` is:

    .. math::
        N = \left\lfloor\frac{L}{\text{window_length}}\right\rfloor

    Args:
        sampling_intervals: Sampling intervals for each session.
            Typically obtained from
            :meth:`~torch_brain.datasets.Dataset.get_sampling_intervals`.
        window_length: Duration of each sampled window in seconds.
        seed: Seed for jitter and shuffling. If set, each epoch gets its own
            reproducible windows. If ``None`` (default), uses PyTorch's global RNG.
        generator: Deprecated, use :obj:`seed` instead.
        drop_short: If ``True`` (default), intervals shorter than
            :obj:`window_length` are silently skipped with a warning logged. If
            ``False``, a :exc:`ValueError` is raised for any short interval.

    Example

    .. code-block:: pycon

        >>> from torch_brain.data import Interval
        >>> from torch_brain.samplers import RandomFixedWindowSampler

        >>> sampling_intervals = {
        ...     "session_1": Interval(0.0, 100.0),
        ...     "session_2": Interval(0.0, 200.0),
        ... }
        >>> sampler = RandomFixedWindowSampler(
        ...     sampling_intervals=sampling_intervals,
        ...     window_length=1.0,
        ...     seed=123,
        ... )
        >>> len(sampler)
        300
    """

    def __init__(
        self,
        *,
        sampling_intervals: dict[str, Interval],
        window_length: float,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        drop_short: bool = True,
    ):
        if window_length <= 0:
            raise ValueError("window_length must be greater than 0.")
        if generator is not None and seed is not None:
            raise ValueError("generator and seed cannot both be set.")
        if generator is not None:
            warnings.warn(
                "The `generator` argument of `RandomFixedWindowSampler` is deprecated and "
                "will be removed in a future version. Pass `seed` instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        self.sampling_intervals = sampling_intervals
        self.window_length = window_length
        self.generator = generator
        self.drop_short = drop_short
        self.seed = seed
        self._epoch = 0

    @cached_property
    def _estimated_len(self) -> int:
        num_samples = 0
        total_short_dropped = 0.0

        for intervals in self.sampling_intervals.values():
            for start, end in zip(intervals.start, intervals.end, strict=True):
                interval_length = end - start
                if interval_length < self.window_length:
                    if self.drop_short:
                        total_short_dropped += interval_length
                        continue
                    else:
                        raise ValueError(
                            f"Interval {(start, end)} is too short to sample from. "
                            f"Minimum length is {self.window_length}."
                        )

                num_samples += math.floor(interval_length / self.window_length)

        if self.drop_short and total_short_dropped > 0:
            logging.warning(
                f"Skipping {total_short_dropped} seconds of data due to short "
                f"intervals. Remaining: {num_samples * self.window_length} seconds."
            )
            if num_samples == 0:
                raise ValueError("All intervals are too short to sample from.")
        return num_samples

    def __len__(self):
        r"""Returns the estimated number of samples per epoch across all sessions."""
        return self._estimated_len

    def set_epoch(self, epoch: int) -> None:
        r"""Sets which epoch to sample next.

        Use this when resuming from a checkpoint, and before every epoch in distributed
        training. Otherwise, the sampler moves to the next epoch on its own.

        Args:
            epoch: Epoch number, starting from 0.
        """
        if self.seed is None:
            warnings.warn(
                "`set_epoch()` has no effect on the samples when `seed` is not set.",
                stacklevel=2,
            )
        self._epoch = epoch

    def _next_generator(self) -> torch.Generator | None:
        if self.seed is None:
            return self.generator
        # Must be on the default device, since that's where torch samples from
        generator = torch.Generator(device=torch.empty(0).device)
        generator.manual_seed(self.seed + self._epoch)
        # Advance before yielding, so that ending an epoch early can't repeat it
        self._epoch += 1
        return generator

    def __iter__(self):
        r"""Yields shuffled :class:`~torch_brain.datasets.DatasetIndex` objects with random temporal jitter."""
        if len(self) == 0.0:
            raise ValueError("All intervals are too short to sample from.")

        generator = self._next_generator()
        indices = []
        for session_name, sampling_intervals in self.sampling_intervals.items():
            for start, end in sampling_intervals:
                interval_length = end - start
                if interval_length < self.window_length:
                    if self.drop_short:
                        continue
                    else:
                        raise ValueError(
                            f"Interval {(start, end)} is too short to sample from. "
                            f"Minimum length is {self.window_length}."
                        )

                # sample a random offset
                left_offset = (
                    torch.rand(1, generator=generator).item() * self.window_length
                )

                indices_ = [
                    DatasetIndex(
                        session_name, t.item(), (t + self.window_length).item()
                    )
                    for t in torch.arange(
                        start + left_offset,
                        end,
                        self.window_length,
                        dtype=torch.float64,
                    )
                    if t + self.window_length <= end
                ]

                if len(indices_) > 0:
                    indices.extend(indices_)
                    right_offset = end - indices[-1].end
                else:
                    right_offset = end - start - left_offset

                # if there is one sample worth of data, add it
                # this ensures that the number of samples is always consistent
                if right_offset + left_offset >= self.window_length:
                    if right_offset > left_offset:
                        indices.append(
                            DatasetIndex(session_name, end - self.window_length, end)
                        )
                    else:
                        indices.append(
                            DatasetIndex(
                                session_name, start, start + self.window_length
                            )
                        )

        # shuffle
        for idx in torch.randperm(len(indices), generator=generator):
            yield indices[idx]
