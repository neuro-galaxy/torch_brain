from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist


# Subclasses DistributedSampler so that Lightning doesn't split the samples again
class DistributedSamplerWrapper(torch.utils.data.DistributedSampler):
    r"""Splits the samples of any sampler across the ranks of a distributed run.

    Use this when you are working with
    `PyTorch's DDP <https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html>`__,
    so that each rank loads a different share of the samples.

    .. important::
        The wrapped sampler must give the same samples in the same order on every rank.
        If it is random, set its :obj:`seed` to the same value on all ranks.

    .. warning::
        With ``drop_last=False``, some ranks may run more steps than others.
        Any inter-rank communication during the evaluation loop can therefore
        cause a deadlock.

    .. note::
        If you are using PyTorch Lightning or Hugging Face Accelerate, they split
        samples across ranks on their own, so you shouldn't need to use this wrapper.

    Args:
        sampler: The sampler to split. It must also define a length (via the
            ``__len__`` method).
        num_replicas: Number of ranks. If ``None`` (default), taken from the current
            process group, which must already be initialized.
        rank: Rank of the current process. If ``None`` (default), taken from the current
            process group, which must already be initialized.
        drop_last: If ``True``, drops the last few samples so that all ranks get the same
            number of samples. Use this for training, where ranks must run the same
            number of steps. If ``False``, keeps every sample (e.g. for evaluation), so
            some ranks can get one more sample than others. Unlike
            :class:`torch.utils.data.DistributedSampler`, this never repeats samples to
            even out the ranks.

    Example

    .. code-block:: pycon

        >>> from torch_brain.data import Interval
        >>> from torch_brain.samplers import (
        ...     DistributedSamplerWrapper,
        ...     RandomFixedWindowSampler,
        ... )

        >>> sampler = DistributedSamplerWrapper(
        ...     RandomFixedWindowSampler(
        ...         sampling_intervals={"session_1": Interval(0.0, 101.0)},
        ...         window_length=1.0,
        ...         seed=42,
        ...     ),
        ...     num_replicas=2,  # not needed after init_process_group()
        ...     rank=0,  # not needed after init_process_group()
        ...     drop_last=True,
        ... )
        >>> len(sampler)
        50
        >>> for epoch in range(3):
        ...     sampler.set_epoch(epoch)
        ...     for index in sampler:  # or a DataLoader that uses this sampler
        ...         pass
    """

    def __init__(
        self,
        sampler: torch.utils.data.Sampler,
        num_replicas: int | None = None,
        rank: int | None = None,
        *,
        drop_last: bool,
    ):
        # Skips super().__init__(), whose `num_samples` and `total_size` count padding
        if num_replicas is None:
            num_replicas = dist.get_world_size()
        if rank is None:
            rank = dist.get_rank()
        if not 0 <= rank < num_replicas:
            raise ValueError(
                f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]"
            )

        self.sampler = sampler
        self.num_replicas = num_replicas
        self.rank = rank
        self.drop_last = drop_last

    def __len__(self) -> int:
        r"""Returns the number of samples for this rank."""
        num_samples = len(self.sampler)
        if self.drop_last:
            return num_samples // self.num_replicas
        return len(range(self.rank, num_samples, self.num_replicas))

    def __iter__(self) -> Iterator[Any]:
        r"""Yields this rank's samples: every :obj:`num_replicas`-th one, starting at :obj:`rank`."""
        # Must stay a generator: DataLoader can call iter() more than once per epoch,
        # and each pass over the wrapped sampler can advance its epoch
        samples = list(self.sampler)
        stop = None
        if self.drop_last:
            stop = len(samples) // self.num_replicas * self.num_replicas
        samples = samples[self.rank : stop : self.num_replicas]
        yield from samples

    def set_epoch(self, epoch: int) -> None:
        r"""Calls ``set_epoch`` on the wrapped sampler, if it has one.

        Args:
            epoch: Epoch number, starting from 0.
        """
        set_epoch = getattr(self.sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)
