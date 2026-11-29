from __future__ import annotations

from dataclasses import dataclass, replace

import h5py
import numpy as np


@dataclass(frozen=True)
class LazyOps:
    r"""Index selection and time shift that are pending on an HDF5-backed object.

    Data is always read as ``ds[lo_idx:hi_idx][mask]``, and ``shift`` is subtracted
    from time keys. All indices and masks are along the first dimension, which every
    attribute shares. ``unresolved_slice`` is a time slice whose ``lo_idx:hi_idx`` is
    not known yet. It must be turned into indices with
    :meth:`resolve_unresolved_slice` before reading, masking or slicing by index.

    Instances are immutable, so a parent and its slices can share them safely.
    Every method returns a new :obj:`LazyOps`.
    """

    lo_idx: int = 0
    """Start index (inclusive) to read."""

    hi_idx: int | None = None
    """End index (exclusive) to read, or ``None`` to read to the end."""

    mask: np.ndarray | None = None
    """Boolean mask over ``lo_idx:hi_idx``, applied after slicing."""

    shift: float = 0.0
    """Offset subtracted from time keys."""

    unresolved_slice: tuple[float, float] | None = None
    """Pending ``(start, end)`` slice in file time, not yet resolved to indices."""

    def apply(
        self, ds: h5py.Dataset | np.ndarray, is_timekey: bool = False
    ) -> np.ndarray:
        r"""Read the selected part of ``ds``."""
        assert self.unresolved_slice is None
        out = ds[self.lo_idx : self.hi_idx]
        if self.mask is not None:
            out = out[self.mask]
        if is_timekey and self.shift:
            out = out - self.shift
        return out

    def maybe_first_dim(self) -> int | None:
        r"""Size of the first dimension after selection, or ``None`` if unknown."""
        if self.unresolved_slice is not None:
            return None
        if self.mask is not None:
            return int(np.count_nonzero(self.mask))
        if self.hi_idx is not None:
            return self.hi_idx - self.lo_idx
        return None

    def select_by_mask(self, mask: np.ndarray) -> LazyOps:
        r"""Apply a boolean mask on top of the current selection."""
        assert self.unresolved_slice is None
        if self.mask is None:
            return replace(self, mask=mask.copy())
        new_mask = self.mask.copy()
        new_mask[new_mask] = mask
        return replace(self, mask=new_mask)

    def slice_index(self, lo_idx: int, hi_idx: int, shift: float = 0.0) -> LazyOps:
        r"""Slice the current selection (i.e. after masking) by index."""
        assert self.unresolved_slice is None
        mask = self.mask
        if mask is not None:
            # map lo_idx:hi_idx back to indices into ds[self.lo_idx:self.hi_idx]
            kept = np.flatnonzero(mask)
            kept = np.append(kept, kept[-1] + 1 if kept.size else 0)
            lo_idx, hi_idx = kept[lo_idx], kept[hi_idx]
            mask = mask[lo_idx:hi_idx]
        return LazyOps(
            lo_idx=self.lo_idx + lo_idx,
            hi_idx=self.lo_idx + hi_idx,
            mask=mask,
            shift=self.shift + shift,
        )

    def slice_time(self, start: float, end: float, shift: float = 0.0) -> LazyOps:
        r"""Queue a time slice, with ``start`` and ``end`` in current time (i.e. after
        ``shift``)."""
        assert self.hi_idx is None
        start, end = start + self.shift, end + self.shift
        if self.unresolved_slice is not None:
            start = max(start, self.unresolved_slice[0])
            end = min(end, self.unresolved_slice[1])
        return replace(self, unresolved_slice=(start, end), shift=self.shift + shift)

    def resolve_unresolved_slice(self, lo_idx: int, hi_idx: int) -> LazyOps:
        r"""Replace ``unresolved_slice`` with the indices ``lo_idx:hi_idx`` of ``ds``
        that it covers."""
        hi_idx = max(lo_idx, hi_idx)
        mask = None if self.mask is None else self.mask[lo_idx:hi_idx]
        return replace(
            self, lo_idx=lo_idx, hi_idx=hi_idx, mask=mask, unresolved_slice=None
        )
