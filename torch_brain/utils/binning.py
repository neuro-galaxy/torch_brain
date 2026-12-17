import numpy as np

from torch_brain.data import IrregularTimeSeries


def bin_spikes(
    spikes: IrregularTimeSeries,
    num_units: int,
    bin_size: float,
    max_spikes: int | None = None,
    right: bool = True,
    eps: float = 1e-3,
    dtype: np.dtype = np.int32,
    num_bins: int | None = None,
) -> np.ndarray:
    r"""Bins spikes into time bins of size ``bin_size``.

    Notes:
        - The number of units cannot be inferred from a subset of spikes,
          so ``num_units`` must be provided explicitly.
        - Floating-point roundoff can cause ``(end - start) / bin_size`` to be
          very close to an integer without being exact (e.g. 9.99999999).
          The ``eps`` parameter is added before flooring to make the bin-count
          computation numerically robust.

    Args:
        spikes: IrregularTimeSeries object containing the spikes.
        num_units: Number of units in the population.
        bin_size: Size of the time bins in seconds.
        max_spikes: Maximum number of spikes to include per unit per
            bin. If ``None``, no clipping is applied.
        right: Align bins to the end of the spike domain if ``True``, or
            to the start if ``False``.
        eps: Small numerical margin used when inferring the number of bins.
        dtype: Data type of the output binned array. (default ``np.int32``)
        num_bins: Positive number of bins to return, padding or truncating as needed.
            If ``None``, infer the number of full bins from the spike domain.
            A fixed window ending at the domain end includes spikes there.

    Returns:
        Binned spike counts with shape ``(T, N)``, where ``T`` is the number of
        time bins and ``N`` is ``num_units``.
    """
    if num_bins is not None:
        if num_bins <= 0:
            raise ValueError("num_bins must be greater than 0")
        if len(spikes) == 0:
            return np.zeros((num_bins, num_units), dtype=dtype)

    start = spikes.domain.start[0]
    end = spikes.domain.end[-1]
    duration = end - start
    fixed_bins = num_bins is not None

    if num_bins is None:
        discard = duration - np.floor(duration / bin_size + eps) * bin_size
        if discard > 0:
            if right:
                start += discard
            else:
                end -= discard
            spikes = spikes.slice(start, end)

        num_bins = int(round((end - start) / bin_size))
        rate = 1 / bin_size
        timestamps = spikes.timestamps - spikes.domain.start[0]
        bin_index = np.floor(timestamps * rate).astype(np.int64)
        flat_index = bin_index * num_units + spikes.unit_index
    else:
        if isinstance(num_bins, np.integer):
            num_bins = int(num_bins)

        offsets = np.arange(num_bins + 1) * bin_size
        origin = end if right else start

        # 3 * 0.1 comes out slightly above 0.3
        round_edges = round(origin, 9) == origin and round(bin_size, 9) == bin_size

        if right:
            # Work backwards so padding doesn't move the last bin
            offsets = offsets[::-1]
            bin_edges = end - offsets
            if round_edges:
                bin_edges = np.minimum(bin_edges, bin_edges.round(9))
            bin_edges[offsets == duration] = start
        else:
            bin_edges = start + offsets
            if round_edges:
                bin_edges = bin_edges.round(9)

        timestamps = spikes.timestamps
        if bin_edges[-1] == end:
            # Slicing can shift the last spike just past the end
            precision = np.finfo(np.result_type(timestamps, np.float32)).eps
            bin_edges[-1] += precision * max(1, abs(end))

        bin_index = np.searchsorted(bin_edges, timestamps, side="right") - 1
        valid = (bin_index >= 0) & (bin_index < num_bins)
        flat_index = np.ravel_multi_index(
            (bin_index[valid], spikes.unit_index[valid]), (num_bins, num_units)
        )

    counts = np.bincount(flat_index, minlength=num_bins * num_units)
    counts = counts.reshape(num_bins, num_units)

    if not fixed_bins:
        counts = counts.astype(dtype)  # Keep the original cast before clipping
    if max_spikes is not None and (not fixed_bins or max_spikes < len(spikes)):
        np.clip(counts, None, max_spikes, out=counts)

    return counts.astype(dtype, copy=False)
