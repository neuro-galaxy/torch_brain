from __future__ import annotations

from dataclasses import dataclass, replace

import h5py
import numpy as np


@dataclass(frozen=True)
class LazyOps:
    r"""Index selection and time shift that are pending on an HDF5-backed object.

    Data is always read as ``ds[lo_idx:hi_idx][mask]``, and ``time_shift`` is
    subtracted from time keys. We call the rows of ``ds`` this reads the *selection*.
    All indices and masks are along the first dimension, which every attribute
    shares. ``unresolved_slice`` is a time slice whose ``lo_idx:hi_idx`` is not known
    yet. It must be turned into indices with :meth:`resolve_unresolved_slice` before
    reading, masking or narrowing by index.

    Instances are immutable, so a parent and its slices can share them safely.
    Every method returns a new :obj:`LazyOps`.
    """

    lo_idx: int = 0
    """Start index (inclusive) to read."""

    hi_idx: int | None = None
    """End index (exclusive) to read, or ``None`` to read to the end."""

    mask: np.ndarray | None = None
    """Boolean mask over ``lo_idx:hi_idx``, applied after slicing. While
    ``unresolved_slice`` is pending, it covers all of ``ds``."""

    time_shift: float = 0.0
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
        if is_timekey and self.time_shift:
            out = out - self.time_shift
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

    def narrow_index(
        self, relative_lo_idx: int, relative_hi_idx: int, shift: float = 0.0
    ) -> LazyOps:
        r"""Narrow the selection to ``relative_lo_idx:relative_hi_idx``.

        Indices are relative to the selection, i.e. they count only the rows that
        ``mask`` keeps. Both ``lo_idx:hi_idx`` and ``mask`` are narrowed to match, e.g.
        with ``lo_idx=0`` and ``mask=[T, F, T, T]``, ``1:3`` becomes ``lo_idx=2``,
        ``hi_idx=4``, ``mask=[T, T]``. ``shift`` is added to ``time_shift``.
        """
        assert self.unresolved_slice is None
        lo, hi = relative_lo_idx, relative_hi_idx
        mask = self.mask
        if mask is not None:
            # map lo:hi back to indices into ds[self.lo_idx:self.hi_idx]
            kept = np.flatnonzero(mask)
            kept = np.append(kept, kept[-1] + 1 if kept.size else 0)
            lo, hi = int(kept[lo]), int(kept[hi])
            mask = mask[lo:hi]
        return LazyOps(
            lo_idx=self.lo_idx + lo,
            hi_idx=self.lo_idx + hi,
            mask=mask,
            time_shift=self.time_shift + shift,
        )

    def narrow_time(self, start: float, end: float, shift: float = 0.0) -> LazyOps:
        r"""Narrow the selection to times ``start:end``, given in current time (i.e.
        after ``time_shift``). Stays pending as ``unresolved_slice``."""
        assert self.hi_idx is None
        start, end = start + self.time_shift, end + self.time_shift
        if self.unresolved_slice is not None:
            start = max(start, self.unresolved_slice[0])
            end = min(end, self.unresolved_slice[1])
        return replace(
            self,
            unresolved_slice=(start, end),
            time_shift=self.time_shift + shift,
        )

    def resolve_unresolved_slice(self, lo_idx: int, hi_idx: int) -> LazyOps:
        r"""Replace ``unresolved_slice`` with the indices ``lo_idx:hi_idx`` of ``ds``
        that it covers."""
        hi_idx = max(lo_idx, hi_idx)
        mask = None if self.mask is None else self.mask[lo_idx:hi_idx]
        return replace(
            self, lo_idx=lo_idx, hi_idx=hi_idx, mask=mask, unresolved_slice=None
        )
