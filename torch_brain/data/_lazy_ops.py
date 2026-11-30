from __future__ import annotations

from dataclasses import dataclass, replace

import h5py
import numpy as np


@dataclass(frozen=True)
class _LazyOps:
    r"""Helper for tracking index selection operations pending on a lazy object.

    An "index selection" is defined as ``ds[start_idx:end_idx][mask]``.
    Thus, three things need to be tracked: the start/end indices and a mask.
    Additionally, a ``time_shift`` is also tracked to shift time keys properly.

    This class is kept immutable so that parent and its slices can share them safely.

    Attributes:
        start_end_idx: A tuple of the (start_idx, end_idx) selection indices.
            ``None`` if selection indices have not been narrowed yet.
        mask: Boolean mask over ``start_idx:end_idx```, applied after slicing. While
            unresolved, it covers all of ``ds`` instead.
        time_shift: Time offset to be subtracted from time keys.
    """

    start_end_idx: tuple[int, int] | None = None
    mask: np.ndarray | None = None
    time_shift: float = 0.0

    def maybe_first_dim(self) -> int | None:
        """Size of the first dimension after selection. Returns None if unknown"""
        if self.mask is not None:
            return int(np.count_nonzero(self.mask))

        if self.start_end_idx is not None:
            return self.start_end_idx[1] - self.start_end_idx[0]

        return None

    def narrow_mask(self, mask: np.ndarray) -> _LazyOps:
        """Apply a boolean mask on top of the current selection."""
        if self.mask is None:
            return replace(self, mask=mask.copy())
        new_mask = self.mask.copy()
        new_mask[new_mask] = mask
        return replace(self, mask=new_mask)

    def narrow_index(
        self, rel_lo_idx: int, rel_hi_idx: int, shift: float = 0.0
    ) -> _LazyOps:
        r"""TODO(vinam): Update this docstring
        Narrow the selection to ``rel_lo_idx:rel_hi_idx``.

        Indices are relative to the selection, i.e. they count only the rows that
        ``mask`` keeps. Both ``lo_idx:hi_idx`` and ``mask`` are narrowed to match, e.g.
        with ``lo_idx=0`` and ``mask=[T, F, T, T]``, ``1:3`` becomes ``lo_idx=2``,
        ``hi_idx=4``, ``mask=[T, T]``. ``shift`` is added to ``time_shift``.
        """
        lo, hi = rel_lo_idx, rel_hi_idx

        mask = self.mask
        if mask is not None:
            # map lo:hi back to indices into ds[self.lo_idx:self.hi_idx]
            kept = np.flatnonzero(mask)
            kept = np.append(kept, kept[-1] + 1 if kept.size else 0)
            lo, hi = int(kept[lo]), int(kept[hi])
            mask = mask[lo:hi]

        if self.start_end_idx is None:
            new_indices = (lo, hi)
        else:
            new_indices = (self.start_end_idx[0] + lo, self.start_end_idx[0] + hi)

        return _LazyOps(
            start_end_idx=new_indices,
            mask=mask,
            time_shift=self.time_shift + shift,
        )

    def narrow_time(
        self, start: float, end: float, shift: float = 0.0
    ) -> _UnresolvedLazyOps:
        r"""Narrow the selection to times ``start:end``, given in current time (i.e.
        after ``time_shift``). Stays pending as ``unresolved_slice``."""
        if self.start_end_idx is not None:
            raise RuntimeError(
                "``LazyOps.narrow_time`` should not have been called if "
                "start/end indices have already been narrowed. "
                "In this situation only ``narrow_index`` or ``narrow_mask`` "
                "for further narrowing of the selection."
            )

        return _UnresolvedLazyOps(
            start=start + self.time_shift,
            end=end + self.time_shift,
            mask=self.mask,
            time_shift=self.time_shift + shift,
        )

    def apply(
        self, ds: h5py.Dataset | np.ndarray, is_timekey: bool = False
    ) -> np.ndarray:
        r"""Read the selected part of ``ds``. Apply time shift if ``is_timekey``"""
        out = ds

        if self.start_end_idx is not None:
            out = out[self.start_end_idx[0] : self.start_end_idx[1]]

        if self.mask is not None:
            out = out[self.mask]

        if isinstance(out, h5py.Dataset):
            # Indices and mask were both None. So, load the whole array.
            out = out[:]

        if is_timekey and self.time_shift:
            out = out - self.time_shift
        return out


@dataclass(frozen=True)
class _UnresolvedLazyOps:
    r"""Helper for tracking unresolved time-slicing pending on a lazy object.

    This class is kept immutable so that parent and its slices can share them safely.

    Attributes:
        start: Start time of the unresolved slice (in absolute file time)
        end: End time of the unresolved slice (in absolute file time)
        mask: Boolean mask over ``start_idx:end_idx```, applied after slicing. While
            unresolved, it covers all of ``ds`` instead.
        time_shift: Time offset to be subtracted from time keys.
    """

    start: float
    end: float
    mask: np.ndarray | None = None
    time_shift: float = 0.0

    def resolve(self, lo_idx: int, hi_idx: int) -> _LazyOps:
        hi_idx = max(lo_idx, hi_idx)
        return _LazyOps(
            start_end_idx=(lo_idx, hi_idx),
            mask=None if self.mask is None else self.mask[lo_idx:hi_idx],
            time_shift=self.time_shift,
        )

    def narrow_mask(self, mask: np.ndarray) -> _UnresolvedLazyOps:
        if self.mask is None:
            return replace(self, mask=mask.copy())
        new_mask = self.mask.copy()
        new_mask[new_mask] = mask
        return replace(self, mask=new_mask)

    def narrow_time(
        self, start: float, end: float, shift: float = 0.0
    ) -> _UnresolvedLazyOps:
        return replace(
            self,
            start=max(start + self.time_shift, self.start),
            end=min(end + self.time_shift, self.end),
            time_shift=self.time_shift + shift,
        )


@dataclass(frozen=True)
class OldLazyOps:
    r"""Track index selection, mask, and time shift that are pending on a lazy object.

    Slicing can be in two states: unresolved or resolved.

    When a slice is unresolved:

    - ``unresolved_slice`` holds the pending ``(start, end)`` time slice.
    - ``lo_idx:hi_idx`` is not known yet (it stays at its default ``0:None``).
    - There could be a ``mask`` (from an earlier ``select_by_mask``), which covers all
      of ``ds``.
    - It must be turned into indices with :meth:`resolve_unresolved_slice` before
      reading, masking or narrowing by index.

    Once a slice is resolved:

    - ``lo_idx`` and ``hi_idx`` are known. Before the first slice, ``hi_idx`` is
      ``None``, i.e. read to the end.
    - ``lo_idx``, ``hi_idx`` and ``mask`` together define the *selection*, which is
      read as ``ds[lo_idx:hi_idx][mask]``.
    - ``time_shift`` is subtracted from time keys.
    - The slice can never become unresolved again.

    Instances are immutable, so a parent and its slices can share them safely. All
    methods return a new :obj:`LazyOps`.

    Attributes:
        lo_idx: Start index of the selection (inclusive).
        hi_idx: End index of the selection (exclusive), or ``None`` to read to the
            end.
        mask: Boolean mask over ``lo_idx:hi_idx``, applied after slicing. While
            unresolved, it covers all of ``ds`` instead.
        time_shift: Time offset subtracted from time keys.
        unresolved_slice: ``(start, end)`` in file time while unresolved, ``None``
            once resolved.
    """

    lo_idx: int = 0
    hi_idx: int | None = None
    mask: np.ndarray | None = None
    time_shift: float = 0.0
    unresolved_slice: tuple[float, float] | None = None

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

    def select_by_mask(self, mask: np.ndarray) -> _LazyOps:
        r"""Apply a boolean mask on top of the current selection."""
        assert self.unresolved_slice is None
        if self.mask is None:
            return replace(self, mask=mask.copy())
        new_mask = self.mask.copy()
        new_mask[new_mask] = mask
        return replace(self, mask=new_mask)

    def narrow_index(
        self, relative_lo_idx: int, relative_hi_idx: int, shift: float = 0.0
    ) -> _LazyOps:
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
        return _LazyOps(
            lo_idx=self.lo_idx + lo,
            hi_idx=self.lo_idx + hi,
            mask=mask,
            time_shift=self.time_shift + shift,
        )

    def narrow_time(self, start: float, end: float, shift: float = 0.0) -> _LazyOps:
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

    def resolve_unresolved_slice(self, lo_idx: int, hi_idx: int) -> _LazyOps:
        r"""Replace ``unresolved_slice`` with the indices ``lo_idx:hi_idx`` of ``ds``
        that it covers."""
        hi_idx = max(lo_idx, hi_idx)
        mask = None if self.mask is None else self.mask[lo_idx:hi_idx]
        return replace(
            self, lo_idx=lo_idx, hi_idx=hi_idx, mask=mask, unresolved_slice=None
        )
