import operator

import numpy as np

from torch_brain.data import IrregularTimeSeries


def bin_spikes(
    spikes: IrregularTimeSeries,
    num_units: int,
    bin_size: float,
    *,
    max_spikes: int | None = None,
    num_bins: int | None = None,
    right: bool = True,
    eps: float = 1e-3,
    dtype: np.dtype = np.int32,
) -> np.ndarray:
    r"""Bins spikes into time bins of size `bin_size`. If the total time spanned by
    the spikes is not a multiple of `bin_size`, the spikes are truncated to the nearest
    multiple of `bin_size`. If `right` is True, the spikes are truncated from the left
    end of the time series, otherwise they are truncated from the right end. If
    `num_bins` is given, that many bins are returned instead.

    Notes:
        - The number of units cannot be inferred from a subset of spikes,
          so ``num_units`` must be provided explicitly.
        - Floating-point roundoff can cause ``(end - start) / bin_size`` to be
          very close to an integer without being exact (e.g. 9.99999999).
          The ``eps`` parameter is added before flooring to make the bin-count
          computation numerically robust.
        - Timestamps should be ``float64``. With ``float32``, rounding can move a
          spike at the edge of the domain just outside it, and it is then ignored.

    Args:
        spikes: IrregularTimeSeries object containing the spikes.
        num_units: Number of units in the population.
        bin_size: Size of the time bins in seconds.
        max_spikes: Maximum number of spikes to include per unit per
            bin. If ``None``, no clipping is applied.
        num_bins: Number of time bins to return. Bins line up with the domain end if
            ``right`` is ``True``, otherwise at the domain start. The other side is
            truncated or padded with zeros. Bins only partly inside the domain are
            kept, and a spike exactly at the domain end goes in the last bin that
            overlaps the domain. If ``None``, return only the full bins that fit in
            the domain.
        right: Decide which side gets truncated when duration is not
            a multiple of ``bin_size``. If ``True``, excess spikes are truncated from the left edge.
        eps: Small numerical margin used when inferring the number of bins.
        dtype: Data type of the output binned array. (default ``np.int32``)

    Returns:
        Binned spike counts with shape ``(T, N)``, where ``T`` is the number of
        time bins and ``N`` is ``num_units``.
    """
    if num_bins is not None:
        # An np.int8 could overflow below. Unlike int(), this rejects floats.
        num_bins = operator.index(num_bins)

        if num_bins <= 0:
            raise ValueError("num_bins must be greater than 0")
        if len(spikes) == 0:
            return np.zeros((num_bins, num_units), dtype=dtype)

        duration = spikes.domain.end[-1] - spikes.domain.start[0]

        # NumPy 1 would otherwise keep float32 timestamps as float32, which is too coarse
        ts = spikes.timestamps.astype(np.float64) - spikes.domain.start[0]

        # NumPy 2 would otherwise round `domain_bins * bin_size` to float32
        bin_size = float(bin_size)

        # Ignore spikes outside the domain, which the clip below would otherwise count
        keep = (ts >= -1e-9) & (ts <= duration + 1e-9)

        # Bin the whole domain first, so that `num_bins` only decides which bins to
        # return. By default, a single spike has a zero-length domain but still needs
        # one bin. The 1e-9 absorbs floating-point roundoff, so that a spike on an edge
        # goes in the later bin (0.3 / 0.1 is just below 3) and no extra bin is added.
        domain_bins = max(1, int(np.ceil((duration - 1e-9) / bin_size)))
        first_edge = duration - domain_bins * bin_size if right else 0
        bin_index = np.floor((ts - first_edge + 1e-9) / bin_size).astype(np.int64)

        # Put spikes at the domain end in the last bin
        bin_index = np.clip(bin_index, 0, domain_bins - 1)
        if right:
            # Line up the last bins instead of the first
            bin_index += num_bins - domain_bins
        keep &= (bin_index >= 0) & (bin_index < num_bins)

        return _count_spikes(
            bin_index[keep],
            spikes.unit_index[keep],
            num_bins,
            num_units,
            max_spikes,
            dtype,
        )

    start = spikes.domain.start[0]
    end = spikes.domain.end[-1]

    # Compute how much time must be discarded so that the duration
    # is an exact multiple of `bin_size`. The epsilon stabilizes
    # the floor operation under floating-point roundoff.
    discard = (end - start) - np.floor(((end - start) / bin_size) + eps) * bin_size
    # In theory, `discard` should always be non-negative.
    # Floating-point roundoff may make it slightly negative,
    # in that case, we avoid reslicing to prevent dropping the last spike.
    if discard > 0:
        if right:
            start += discard
        else:
            end -= discard
        # reslice
        spikes = spikes.slice(start, end)

    num_bins = round((end - start) / bin_size)

    rate = 1 / bin_size  # avoid precision issues
    # Handle timestamps when the domain start is non-zero
    ts = spikes.timestamps - spikes.domain.start[0]
    # int64 cast avoids overflow when num_bins * num_units is large.
    bin_index = np.floor(ts * rate).astype(np.int64)
    return _count_spikes(
        bin_index, spikes.unit_index, num_bins, num_units, max_spikes, dtype
    )


def _count_spikes(bin_index, unit_index, num_bins, num_units, max_spikes, dtype):
    """Count spikes per (bin, unit), with shape ``(num_bins, num_units)``."""
    flat_index = bin_index * num_units + unit_index
    # minlength ensures trailing zero-count cells are not truncated before the reshape.
    counts = np.bincount(flat_index, minlength=num_bins * num_units)
    if max_spikes is not None:
        # Clip before the cast, which could overflow
        counts = np.minimum(counts, max_spikes)
    return counts.reshape(num_bins, num_units).astype(dtype)
