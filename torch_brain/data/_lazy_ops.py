from __future__ import annotations

from dataclasses import dataclass, replace

import h5py
import numpy as np


@dataclass(frozen=True, eq=False)
class _LazyOps:
    r"""Helper for tracking index selection operations pending on a lazy object.

    An "index selection" is defined as ``ds[start_idx:end_idx][mask]``.
    Thus, three things need to be tracked: the start/end indices and a mask.
    Additionally, a ``time_shift`` is also tracked to shift time keys properly.

    This class is kept immutable so that parent and its slices can share them safely.

    .. note::
        If ``start_idx`` > ``end_idx``, then ``end_idx`` is clamped to ``start_idx``.
        This prevents a malformed index slice.

    Attributes:
        start_end_idx: A tuple of the (start_idx, end_idx) selection indices.
            ``None`` if selection indices have not been narrowed yet.
        mask: Boolean mask over ``start_idx:end_idx``, applied after slicing. While
            unresolved, it covers all of ``ds`` instead.
        time_shift: Time offset to be subtracted from time keys.
    """

    start_end_idx: tuple[int, int] | None = None
    mask: np.ndarray | None = None
    time_shift: float = 0.0

    def __post_init__(self):
        # Ensure end_idx >= start_idx. Clamp end_idx to start_idx if it is lower.
        if self.start_end_idx is not None:
            start_idx, end_idx = self.start_end_idx
            if end_idx < start_idx:
                object.__setattr__(self, "start_end_idx", (start_idx, start_idx))

    def maybe_first_dim(self) -> int | None:
        """Size of the first dimension after selection. Returns None if unknown"""
        if self.mask is not None:
            return int(np.count_nonzero(self.mask))

        if self.start_end_idx is not None:
            start_idx, end_idx = self.start_end_idx
            return end_idx - start_idx

        return None

    def narrow_mask(self, mask: np.ndarray) -> _LazyOps:
        """Apply a boolean mask on top of the current selection."""
        if self.mask is None:
            return replace(self, mask=mask.copy())

        # If we already had a mask, the new mask is to be applied _on top_
        # of the previous one (i.e. new selection should be ds[mask_prev][mask]).
        # We achieve this by updating the True-locations of previous mask with
        # the new mask, which has the same effect (more efficient than keeping
        # around multiple masks that are to be applied in succession).
        new_mask = self.mask.copy()
        new_mask[new_mask] = mask
        return replace(self, mask=new_mask)

    def narrow_index(
        self, rel_start_idx: int, rel_end_idx: int, shift: float = 0.0
    ) -> _LazyOps:
        """Narrow the current selection to ``rel_start_idx:rel_end_idx``.

        If before this method, the selection looked like ``ds[start_idx:end_idx][mask]``,
        after this method, it will look like
        ``ds[start_idx:end_idx][mask][rel_start_idx:rel_end_idx]``.
        In other words, indices are relative to the current selection, i.e. they count
        only the rows that the previous index slice and ``mask`` keep.
        ``shift`` is added to ``time_shift``.

        This is to be used when the time key used for slicing (e.g. ``timestamps``, or
        ``start``/``end`` for intervals) is already loaded, so the indices of the slice
        can be found directly.

        .. note::
            This method can only *narrow* the selection, never widen it.
            Both indices must lie in ``[0, n]``, where ``n`` is the size of the
            current selection. Negative (i.e. counted from the end) indices are not
            allowed. If ``rel_end_idx < rel_start_idx``, the selection becomes empty.
        """
        lo, hi = rel_start_idx, rel_end_idx
        if lo < 0 or hi < 0:
            raise ValueError(
                f"Invalid relative indices ({lo}, {hi}). Indices must be non-negative."
            )
        hi = max(lo, hi)  # reversed indices mean an empty selection

        mask = self.mask
        if mask is not None:
            # map lo:hi back to indices into ds[start_idx:end_idx]
            kept = np.flatnonzero(mask)
            kept = np.append(kept, kept[-1] + 1 if kept.size else 0)
            if hi >= len(kept):
                raise ValueError(
                    f"Relative indices ({rel_start_idx}, {rel_end_idx}) exceed the "
                    f"size of the current selection ({len(kept) - 1})."
                )
            lo, hi = int(kept[lo]), int(kept[hi])
            mask = mask[lo:hi]

        if self.start_end_idx is None:
            new_indices = (lo, hi)
        else:
            prev_start_idx, prev_end_idx = self.start_end_idx
            new_indices = (prev_start_idx + lo, prev_start_idx + hi)
            if new_indices[1] > prev_end_idx:
                raise ValueError(
                    f"Relative indices ({rel_start_idx}, {rel_end_idx}) exceed the "
                    f"size of the current selection ({prev_end_idx - prev_start_idx})."
                )

        return _LazyOps(
            start_end_idx=new_indices,
            mask=mask,
            time_shift=self.time_shift + shift,
        )

    def narrow_time(
        self, start: float, end: float, shift: float = 0.0
    ) -> _UnresolvedLazyOps:
        r"""Narrow the selection via a time-slice.

        .. note::

            This is only possible to do if indices have not previously been narrowed
            via :meth:`narrow_index`. If indices have been narrowed, you should use
            :meth:`narrow_index` to further narrow them.
        """
        if self.start_end_idx is not None:
            raise RuntimeError(
                "``_LazyOps.narrow_time`` should not have been called if "
                "start/end indices have already been narrowed. "
                "In this situation, use only ``narrow_index`` or ``narrow_mask`` "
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
            start_idx, end_idx = self.start_end_idx
            out = out[start_idx:end_idx]

        if self.mask is not None:
            out = out[self.mask]

        if isinstance(out, h5py.Dataset):
            # Indices and mask were both None. So, load the whole array.
            out = out[:]

        if is_timekey and self.time_shift:
            out = out - self.time_shift
        return out


@dataclass(frozen=True, eq=False)
class _UnresolvedLazyOps:
    r"""Helper for tracking a time slice when start/end indices are not known yet.

    Finding the indices of a time slice requires loading timestamps, which is
    deferred until an attribute is accessed. Until then, the slice is kept as
    ``start`` and ``end`` times.
    Shrinking the slice further is possible (``narrow_time``), but masking (``narrow_mask``)
    or slicing by index (``narrow_index``) is not possible in this state.
    Once indices are found, :meth:`resolve` turns it into a :obj:`_LazyOps`.

    This class is kept immutable so that a parent and its slices can share it safely.

    Attributes:
        start: Start time of the pending slice, in file time (i.e. before
            ``time_shift``).
        end: End time of the pending slice, in file time.
        mask: Boolean mask over all of ``ds`` (from masking before the slice), or
            ``None``. :meth:`resolve` cuts it down to the resolved indices.
        time_shift: Time offset to be subtracted from time keys.
    """

    start: float
    end: float
    mask: np.ndarray | None = None
    time_shift: float = 0.0

    def resolve(self, start_idx: int, end_idx: int) -> _LazyOps:
        r"""Convert to a :obj:`_LazyOps`, given the start/end indices."""
        return _LazyOps(
            start_end_idx=(start_idx, end_idx),
            mask=None if self.mask is None else self.mask[start_idx:end_idx],
            time_shift=self.time_shift,
        )

    def narrow_time(
        self, start: float, end: float, shift: float = 0.0
    ) -> _UnresolvedLazyOps:
        """Shrink the slice to ``start:end`` relative to ``self.time_shift``."""
        return replace(
            self,
            start=max(start + self.time_shift, self.start),
            end=min(end + self.time_shift, self.end),
            time_shift=self.time_shift + shift,
        )
