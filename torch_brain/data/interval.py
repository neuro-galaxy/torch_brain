from __future__ import annotations

import copy
import logging
from typing import Literal

import h5py
import numpy as np
import pandas as pd

from ._lazy_ops import _LazyOps, _UnresolvedLazyOps
from .arraydict import ArrayDict
from .typing import ArrayLike
from .utils import (
    _check_hdf5_object,
    _check_lazy_element_shapes,
    _check_timekeys,
    _check_unicode_keys,
    _validate_select_by_mask_input,
)

# Tolerance (in seconds) when checking that times are within a domain.
_DOMAIN_TOLERANCE = 1e-6


class Interval(ArrayDict):
    r"""An interval object is a set of time intervals each defined by a start time and
    an end time. For :obj:`Interval`, we do not need to define a domain, since the
    interval itself is its own domain.

    Args:
        start: an array-like of start times of shape (N,) or a float.
        end: an array-like of end times of shape (N,) or a float.
        timekeys: a list of strings that specify which attributes are time-based
            attributes. This ensures that these attributes are updated appropriately
            when slicing. :obj:`"start"` and :obj:`"end"` are always included.
        **kwargs: array-like objects (e.g. numpy arrays, lists or tuples) that share
            the same first dimension N. Each value is cast to a numpy array internally.

    .. note::
        All time-based attributes are expected to be absolute times in seconds. They
        must be on the same clock as the rest of the data, since slicing may shift
        them to the new start time. Validation will probably not catch this type of error.

    Example

    .. code-block:: pycon

        >>> from torch_brain.data import Interval

        >>> intervals = Interval(
        ...    start=[0., 1., 2.],
        ...    end=[1., 2., 3.],
        ...    go_cue_time=[0.5, 1.5, 2.5],
        ...    drifting_gratings_dir=[0, 45, 90],
        ...    timekeys=["start", "end", "go_cue_time"],
        ... )

        >>> intervals
        Interval(
          start: array, shape=(3,), dtype=float64,
          end: array, shape=(3,), dtype=float64,
          go_cue_time: array, shape=(3,), dtype=float64,
          drifting_gratings_dir: array, shape=(3,), dtype=int64,
        )

        >>> intervals.keys()
        ['start', 'end', 'go_cue_time', 'drifting_gratings_dir']

        >>> intervals.is_sorted()
        True

        >>> intervals.is_disjoint()
        True

        >>> sliced = intervals.slice(1.5, 2.5)
        >>> sliced
        Interval(
          start: array, shape=(2,), dtype=float64,
          end: array, shape=(2,), dtype=float64,
          go_cue_time: array, shape=(2,), dtype=float64,
          drifting_gratings_dir: array, shape=(2,), dtype=int64,
        )

    An :obj:`Interval` object with a single interval can be simply created by passing
    a single float to the :obj:`start` and :obj:`end` arguments.

    Example

    .. code-block:: pycon

        >>> Interval(0., 1.)
        Interval(
          start: array, shape=(1,), dtype=float64,
          end: array, shape=(1,), dtype=float64,
        )
    """

    _sorted: bool | None = None
    _timekeys: list[str]
    start: np.ndarray
    end: np.ndarray

    def __init__(
        self,
        start: int | float | ArrayLike,
        end: int | float | ArrayLike,
        *,
        timekeys: list[str] | None = None,
        **kwargs: ArrayLike,
    ):
        # we allow for scalar start and end, since it is common to have a single
        # interval especially when defining a domain
        if isinstance(start, (int, float)):
            start = np.array([start], dtype=np.float64)

        if isinstance(end, (int, float)):
            end = np.array([end], dtype=np.float64)

        super().__init__(start=start, end=end, **kwargs)

        self._init_timekeys(timekeys)

    def _init_timekeys(self, timekeys: list[str] | None = None) -> None:
        r"""Initializes the time keys for the time series.

        Args:
            timekeys: A list of time-based attribute names.
        """

        if timekeys is None:
            timekeys = []
        if "start" not in timekeys:
            timekeys.append("start")
        if "end" not in timekeys:
            timekeys.append("end")
        for key in timekeys:
            if key not in self.keys():
                raise ValueError(f"Time attribute {key} not found in data.")

        self._timekeys = timekeys

    def _check_start_end(self, which: Literal["start", "end", "both"] = "both") -> None:
        r"""Checks the validity of the start and/or end attributes. Raises an error if invalid.

        Args:
            which: Which attribute to check the validity of: :obj:`'start'`, :obj:`'end': or
                :obj:`'both':.
        """

        if which not in ["both", "start", "end"]:
            raise ValueError(
                f"'which' must be 'both', 'start' or 'end', but got {which}."
            )

        check_names = ["start", "end"] if which == "both" else [which]

        for name in check_names:
            value = self.__dict__[name]
            if value.ndim != 1:
                raise ValueError(f"{name} must be 1D.")
            if np.isnan(value).any():
                raise ValueError(f"{name} cannot contain NaNs.")
            if value.dtype != np.float64:
                logging.warning(
                    f"Interval {name} is of type {value.dtype} not of type float64."
                )

        if which == "both":
            start_length = len(self.__dict__["start"])
            end_length = len(self.__dict__["end"])
            if start_length != end_length:
                raise ValueError(
                    f"start and end must have the same length, but found {start_length} and {end_length}."
                )

            if not (np.isfinite(self.start).all() and np.isfinite(self.end).all()):
                raise ValueError("start and end must be finite.")

            num_reversed = np.count_nonzero(self.start > self.end)
            if num_reversed > 0:
                raise ValueError(
                    f"start must not be greater than end, but it is for {num_reversed} "
                    f"out of {start_length} intervals."
                )

    def timekeys(self):
        r"""Returns a list of all time-based attributes."""
        return self._timekeys

    def register_timekey(self, timekey: str):
        r"""Register a new time-based attribute.

        Args:
            timekey: Name of an existing attribute. It must contain absolute times in
                seconds, on the same clock as the rest of the data, as slicing may
                shift it to a new start time.
        """
        if timekey not in self.keys():
            raise ValueError(f"'{timekey}' cannot be found in \n {self}.")
        if timekey not in self._timekeys:
            self._timekeys.append(timekey)

    def __delattr__(self, name):
        if name in ("start", "end"):
            raise AttributeError(
                f"Cannot delete '{name}' from {self.__class__.__name__}."
            )
        super().__delattr__(name)
        if name in self._timekeys:
            self._timekeys.remove(name)

    def __setattr__(self, name, value):
        super().__setattr__(name, value)

        if name == "start" or name == "end":
            self._check_start_end(which=name)
            # start or end have been updated, we no longer know whether it is sorted
            # or not
            self._sorted = None

    def _shift(self, offset: float):
        r"""Subtracts ``offset`` from ``start`` and ``end`` in place.

        Bypasses :meth:`__setattr__` validation: shifting by a constant keeps
        ``start``/``end`` 1D, NaN-free, float and in the same order, so the checks
        (and resetting ``_sorted``) would be wasted work on every slice.
        """
        self.__dict__["start"] = self.start - offset
        self.__dict__["end"] = self.end - offset

    def __iter__(self):
        r"""Iterates over the intervals. Will return a tuple of (start, end).
        This iterator will not include other optional attributes.

        Example

        .. code-block:: pycon

            >>> from torch_brain.data import Interval

            >>> intervals = Interval(
            ...     start=[0., 1., 2.],
            ...     end=[1., 2., 3.],
            ...     some_other_attribute=[0, 1, 2],
            ... )

            >>> for start, end in intervals:
            ...     print(start, end)
            0.0 1.0
            1.0 2.0
            2.0 3.0
        """
        yield from zip(self.start, self.end, strict=True)

    def is_disjoint(self):
        r"""Returns :obj:`True` if the intervals are disjoint, i.e. if no two intervals
        overlap."""
        # check if we already know that the sequence is sorted
        # if lazy loading, we'll have to skip this check
        if not self.is_sorted():
            # make a copy and sorted it
            tmp_copy = copy.deepcopy(self)
            # attempt to sort it, this will fail if interval is not disjoint
            try:
                tmp_copy.sort()
            except ValueError:
                # ValueError is returned if intervals are not disjoint
                return False
            return tmp_copy.is_disjoint()
        return bool((self.end[:-1] <= self.start[1:]).all())

    def is_sorted(self):
        r"""Returns :obj:`True` if the intervals are sorted."""
        # check if we already know that the sequence is sorted
        # if lazy loading, we'll have to skip this check
        if self._sorted is None:
            self._sorted = bool(
                (self.start[1:] >= self.start[:-1]).all()
                and (self.end[1:] >= self.end[:-1]).all()
            )
        return self._sorted

    def sort(self):
        r"""Sorts the intervals, and reorders the other attributes accordingly.
        This method is done in place.

        .. note:: This method only works if the intervals are disjoint. If the intervals
            overlap, it is not possible to resolve the order of the intervals, and this
            method will raise an error.
        """
        if not self.is_sorted():
            sorted_indices = np.argsort(self.start, kind="stable")
            for key in self.keys():
                self.__dict__[key] = self.__dict__[key][sorted_indices]
        self._sorted = True

        if not self.is_disjoint():
            raise ValueError("Intervals must be disjoint.")
        return self

    def slice(self, start: float, end: float, reset_origin: bool = True):
        r"""Returns a new :obj:`Interval` object that contains intervals overlapping
        with the window defined by the start and end times.

        An interval is included if it has any overlap with the slicing window. The end
        time is exclusive, so overlaps with only the end timepoint will not be included.

        If :obj:`reset_origin` is set to :obj:`True`, all time attributes will be
        updated to be relative to the new start time.

        .. warning::
            If the intervals are not sorted, they will be automatically sorted in place.

        Args:
            start: Start time.
            end: End time.
            reset_origin: If :obj:`True`, all time attributes will be updated to be
                relative to the new start time. Defaults to :obj:`True`.
        """

        if not self.is_sorted():
            self.sort()

        # anything that starts before the end of the slicing window
        idx_l = np.searchsorted(self.end, start, side="right")

        # anything that will end after the start of the slicing window
        idx_r = np.searchsorted(self.start, end)

        out = self.__class__.__new__(self.__class__)
        out._timekeys = self._timekeys

        for key in self.keys():
            out.__dict__[key] = self.__dict__[key][idx_l:idx_r].copy()

        if reset_origin:
            for key in self._timekeys:
                out.__dict__[key] = out.__dict__[key] - start
        return out

    def select_by_mask(self, mask: ArrayLike):
        r"""Index all arrays with a boolean mask and return a copy.

        Args:
            mask: Boolean array used for masking. The mask needs to be 1-dimensional,
                and of equal length as the object itself. Anything array-like (e.g. a
                list) is accepted and cast to a numpy array.
        """
        out = super().select_by_mask(mask)
        # Un-sorted arrays can become sorted after masking
        out._sorted = True if self._sorted is True else None
        return out

    def select_by_interval(self, interval: Interval):
        r"""Returns a new :obj:`Interval` object that contains intervals overlapping
        with the selection interval.

        An interval is included if it has any overlap with the slicing window(s)
        defined by the selection interval. If the selection interval has multiple
        windows, an interval is included if it has any overlap with any of the
        slicing windows. Interval end times are exclusive, so overlaps with only an
        end timepoint will not be included.

        Args:
            interval: Interval object.
        """

        idx_l = np.searchsorted(self.end, interval.start, side="right")
        idx_r = np.searchsorted(self.start, interval.end)

        mask = np.zeros(len(self), dtype=bool)
        for i in range(len(interval)):
            mask[idx_l[i] : idx_r[i]] = True

        out = self.select_by_mask(mask)
        return out

    def dilate(self, size: float, max_len=None):
        r"""Dilates the intervals by a given size. The dilation is performed in both
        directions. This operation is designed to not create overlapping intervals,
        meaning for a given interval and a given direction, dilation will stop if
        another interval is too close. If distance between two intervals is less than
        :obj:`size`, both of them will dilate until they meet halfway but will never
        overlap. You can think of dilation as inflating ballons that will never merge,
        and will stop each other from moving too far.

        Args:
            size: The size of the dilation.
            max_len: Dilation will not exceed this maximum length. For intervals that
                are already longer than :obj:`max_len`, there will be no dilation. By
                default, there is no maximum length.
        """
        out = copy.deepcopy(self)

        if len(out) == 0:
            # empty interval, nothing to dilate
            return out

        half_way = (self.end[:-1] + self.start[1:]) / 2

        # adjust starts
        dilation = np.full_like(out.start, size)
        if max_len is not None:
            interval_len = out.end - out.start
            dilation = np.minimum(dilation, (max_len - interval_len) / 2)
            dilation = np.clip(dilation, 0, None)

        out.start[0] = out.start[0] - dilation[0]
        out.start[1:] = np.maximum(out.start[1:] - dilation[1:], half_way)

        # adjust ends
        dilation = np.full_like(out.start, size)
        if max_len is not None:
            interval_len = out.end - out.start
            dilation = np.minimum(dilation, (max_len - interval_len))
            dilation = np.clip(dilation, 0, None)

        out.end[:-1] = np.minimum(self.end[:-1] + dilation[:-1], half_way)
        out.end[-1] = out.end[-1] + dilation[-1]
        return out

    def coalesce(self, eps: float = 1e-6):
        r"""Coalesces the intervals that are closer than :obj:`eps`. This operation
        returns a new :obj:`Interval` object, and does not resolve the existing
        attributes.

        Args:
            eps: The distance threshold for coalescing the intervals. Defaults to 1e-6.

        Example:
            >>> interval = Interval(
            ...     start=[0.0, 1.0, 2.0, 5.0, 5.5, 10.0],
            ...     end=[1.0, 2.0, 3.0, 5.5, 7.0, 12.0],
            ... )
            >>> coalesced = interval.coalesce()
            >>> coalesced.start
            array([ 0.,  5., 10.])
            >>> coalesced.end
            array([ 3.,  7., 12.])
        """
        if len(self) == 0:
            return Interval(start=np.array([]), end=np.array([]))

        if eps < 0:
            raise ValueError(f"eps must be non-negative, got eps={eps}")

        if not self.is_sorted():
            self.sort()

        s, e = self.start, self.end

        mask = s[1:] >= e[:-1] + eps
        out_start = np.insert(s[1:][mask], 0, s[0], axis=0)
        out_end = np.append(e[:-1][mask], [e[-1]], axis=0)
        return Interval(out_start, out_end)

    def difference(self, other):
        r"""Returns the difference between two sets of intervals. The intervals are
        redefined as to not intersect with any interval in :obj:`other`.
        """
        if not self.is_disjoint():
            raise ValueError("left Interval object must be disjoint.")
        if not other.is_disjoint():
            raise ValueError("right Interval object must be disjoint.")
        if not self.is_sorted():
            raise ValueError("left Interval object must be sorted.")
        if not other.is_sorted():
            raise ValueError("right Interval object must be sorted.")

        _empty = np.array([], dtype=np.float64)

        if len(self) == 0:
            return Interval(start=_empty, end=_empty)
        if len(other) == 0:
            return Interval(start=self.start.copy(), end=self.end.copy())

        out_starts = []
        out_ends = []

        for i in range(len(self)):
            a, b = self.start[i], self.end[i]
            if a == b:
                left = np.searchsorted(other.end, a, side="left")
                right = np.searchsorted(other.start, b, side="right")
            else:
                left = np.searchsorted(other.end, a, side="right")
                right = np.searchsorted(other.start, b, side="left")

            if left >= right:
                out_starts.append(np.array([a]))
                out_ends.append(np.array([b]))
                continue

            o_starts = other.start[left:right]
            o_ends = other.end[left:right]

            gap_starts = np.concatenate([[a], o_ends])
            gap_ends = np.concatenate([o_starts, [b]])
            keep = gap_starts < gap_ends
            if np.any(keep):
                out_starts.append(gap_starts[keep])
                out_ends.append(gap_ends[keep])

        if not out_starts:
            return Interval(start=_empty, end=_empty)
        return Interval(start=np.concatenate(out_starts), end=np.concatenate(out_ends))

    def split(
        self,
        sizes: list[int] | list[float],
        *,
        shuffle=False,
        random_seed=None,
    ):
        r"""Splits the set of intervals into multiple subsets. This will
        return a number of new :obj:`Interval` objects equal to the number of elements
        in `sizes`. If `shuffle` is set to :obj:`True`, the intervals will be shuffled
        before splitting.

        Args:
            sizes: A list of integers or floats.

                - **Integers**: The list must sum to the number of intervals.
                  Example: ``[60, 20, 20]`` for 100 intervals.

                - **Floats**: The list must sum to 1.0.
                  Example: ``[0.6, 0.2, 0.2]`` for a 60/20/20 split.

            shuffle: If :obj:`True`, the intervals will be shuffled before splitting.
            random_seed: The random seed to use for shuffling.

        Returns:
            A list of :obj:`Interval` objects, one for each element in ``sizes``.

        .. note::
            This method will not guarantee that the resulting sets will be disjoint, if
            the intervals are not already disjoint.

        Examples:
            Split 10 intervals into 60/20/20 sets using integers:

            >>> from torch_brain.data import Interval
            >>> intervals = Interval.linspace(0, 1, 10)
            >>> train, val, test = intervals.split([6, 2, 2])
            >>> print(len(train), len(val), len(test))
            6 2 2

            Split using proportions (floats):

            >>> intervals = Interval.linspace(0, 1, 100)
            >>> train, val, test = intervals.split([0.7, 0.15, 0.15])
            >>> print(len(train), len(val), len(test))
            70 15 15

            Split with shuffling:

            >>> intervals = Interval.linspace(0, 1, 100)
            >>> train, test = intervals.split(
            ...     [0.8, 0.2],
            ...     shuffle=True,
            ...     random_seed=42
            ... )
            >>> print(len(train), len(test))
            80 20
        """

        assert len(sizes) > 1, "must split into at least two sets"
        assert len(sizes) < len(self), f"cannot split {len(self)} intervals into "
        " {len(sizes)} sets"

        # if sizes are floats, convert them to integers
        if all(isinstance(x, float) for x in sizes):
            assert sum(sizes) == 1.0, "sizes must sum to 1.0"
            sizes = [round(x * len(self)) for x in sizes]
            # there might be rounding errors
            # make sure that the sum of sizes is still equal to the number of intervals
            largest = np.argmax(sizes)
            sizes[largest] = len(self) - (sum(sizes) - sizes[largest])
        elif all(isinstance(x, int) for x in sizes):
            assert sum(sizes) == len(self), "sizes must sum to the number of intervals"
        else:
            raise ValueError("sizes must be either all floats or all integers")

        # shuffle
        if shuffle:
            rng = np.random.default_rng(random_seed)  # Create a new generator instance
            idx = rng.permutation(len(self))  # Use the generator for permutation
        else:
            idx = np.arange(len(self))  # Create a sequential index array

        # split
        splits = []
        start = 0
        for size in sizes:
            mask = np.zeros(len(self), dtype=bool)
            mask[idx[start : start + size]] = True
            splits.append(self.select_by_mask(mask))
            start += size

        return splits

    def subdivide(
        self,
        step: float,
        drop_short: bool = False,
    ) -> Interval:
        r"""Subdivides each interval into fixed-duration segments while preserving
        attributes.

        If the last segment of an interval is shorter than :obj:`step`, it will be
        included by default. Set :obj:`drop_short` to :obj:`True` to exclude these
        partial segments. If an interval is shorter than :obj:`step`, it will be
        treated as a partial segment (kept if :obj:`drop_short` is :obj:`False`,
        dropped otherwise).

        Args:
            step: The duration of each segment.
            drop_short: If :obj:`True`, excludes segments shorter than :obj:`step`.
                Defaults to :obj:`False`.

        Returns:
            A new :obj:`Interval` object with the subdivided segments.

        Example

        .. code-block:: pycon

            >>> from torch_brain.data import Interval

            >>> interval = Interval(
            ...     start=[0., 20.],
            ...     end=[10., 30.],
            ...     trial_id=[1, 2]
            ... )
            >>> subdivided = interval.subdivide(2.5)
            >>> subdivided
            Interval(
              start: array, shape=(8,), dtype=float64,
              end: array, shape=(8,), dtype=float64,
              trial_id: array, shape=(8,), dtype=int64,
            )

            >>> subdivided.trial_id
            array([1, 1, 1, 1, 2, 2, 2, 2])
        """
        if len(self) == 0:
            return copy.deepcopy(self)

        subdivided_intervals_starts = []
        subdivided_intervals_ends = []
        original_indices = []

        for i, (start, end) in enumerate(zip(self.start, self.end, strict=True)):
            subdivided = Interval.arange(
                start, end, step=step, include_end=not drop_short
            )
            subdivided_intervals_starts.append(subdivided.start)
            subdivided_intervals_ends.append(subdivided.end)
            original_indices.extend([i] * len(subdivided))

        all_starts = np.concatenate(subdivided_intervals_starts)
        all_ends = np.concatenate(subdivided_intervals_ends)

        kwargs = {}
        for key in self.keys():
            if key in ["start", "end"]:
                continue
            val = getattr(self, key)
            kwargs[key] = val[original_indices]

        return Interval(
            start=all_starts, end=all_ends, timekeys=self.timekeys(), **kwargs
        )

    def validate(self) -> None:
        r"""Validates the object, raising errors if it is invalid.

        .. note:: This covers common problems, but cannot catch every possible issue.
        """

        _check_timekeys(
            {key: self.__dict__[key] for key in self.keys()},
            self._timekeys,
            required=["start", "end"],
        )

        if self._sorted:
            start_not_sorted = (self.start[1:] < self.start[:-1]).any()
            end_not_sorted = (self.end[1:] < self.end[:-1]).any()

            if start_not_sorted and end_not_sorted:
                raise ValueError("start and end are not sorted, but _sorted is True.")
            elif start_not_sorted:
                raise ValueError("start is not sorted, but _sorted is True.")
            elif end_not_sorted:
                raise ValueError("end is not sorted, but _sorted is True.")

        self._check_start_end()

        self._check_shapes()

    @classmethod
    def linspace(cls, start: float, end: float, steps: int):
        r"""Create a regular interval with a given number of samples.

        Args:
            start: Start time.
            end: End time.
            steps: Number of samples.

        Example

        .. code-block:: pycon

            >>> from torch_brain.data import Interval

            >>> interval = Interval.linspace(0., 10., 100)

            >>> interval
            Interval(
              start: array, shape=(100,), dtype=float64,
              end: array, shape=(100,), dtype=float64,
            )
        """
        timestamps = np.linspace(start, end, steps + 1, dtype=np.float64)
        return cls(
            start=timestamps[:-1],
            end=timestamps[1:],
        )

    @classmethod
    def arange(cls, start: float, end: float, step: float, include_end: bool = True):
        r"""Create a grid of intervals with a given step size. If the last step cannot
        reach the end time, a smaller interval will be added, it will stop at the end
        time, and will be shorter than obj:`step`. This behavior can be
        changed by setting `include_end` to :obj:`False`.

        Args:
            start: Start time.
            end: End time.
            step: Step size.
            include_end: Whether to include a partial interval at the end.
        """
        whole_steps = np.floor((end - start) / step).astype(int)
        timestamps = np.linspace(
            start, start + whole_steps * step, whole_steps + 1, dtype=np.float64
        )

        if include_end and timestamps[-1] < end:
            timestamps = np.append(timestamps, end)

        return cls(
            start=timestamps[:-1],
            end=timestamps[1:],
        )

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, unsigned_to_long: bool = True, **kwargs):
        r"""Create an :obj:`Interval` object from a pandas DataFrame. The dataframe
        must have a start time and end time columns. The names of these columns need
        to be "start" and "end" (use `pd.Dataframe.rename` if needed).

        The columns in the DataFrame are converted to arrays when possible, otherwise
        they will be skipped.

        Args:
            df: DataFrame.
            unsigned_to_long: Whether to automatically convert unsigned
              integers to int64 dtype. Defaults to :obj:`True`.
        """
        assert "start" in df.columns, "Column 'start' not found in dataframe."
        assert "end" in df.columns, "Column 'end' not found in dataframe."

        return super().from_dataframe(
            df,
            unsigned_to_long=unsigned_to_long,
            **kwargs,
        )

    @classmethod
    def from_list(cls, interval_list: list[tuple[float, float]]):
        r"""Create an :obj:`Interval` object from a list of (start, end) tuples.

        Args:
            interval_list: List of (start, end) tuples.

        Example

        .. code-block:: pycon

            >>> from torch_brain.data import Interval

            >>> interval_list = [(0, 1), (1, 2), (2, 3)]
            >>> interval = Interval.from_list(interval_list)

            >>> interval.start, interval.end
            (array([0., 1., 2.]), array([1., 2., 3.]))
        """
        start, end = zip(*interval_list, strict=True)  # Unzip the list of tuples
        return cls(
            start=np.array(start, dtype=np.float64),
            end=np.array(end, dtype=np.float64),
        )

    def to_hdf5(self, file):
        r"""Saves the data object to an HDF5 file.

        Args:
            file: HDF5 file.

        .. code-block:: python

                import h5py
                from torch_brain.data import Interval

                interval = Interval(
                    start=[0., 1., 2.],
                    end=[1., 2., 3.],
                    go_cue_time=[0.5, 1.5, 2.5],
                    drifting_gratins_dir=[0, 45, 90],
                    timekeys=["start", "end", "go_cue_time"],
                )

                with h5py.File("data.h5", "w") as f:
                    interval.to_hdf5(f)
        """
        _unicode_keys = []
        for key in self.keys():
            value = getattr(self, key)

            if value.dtype.kind == "U":  # if its a unicode string type
                try:
                    # convert string arrays to fixed length ASCII bytes
                    value = value.astype("S")
                except UnicodeEncodeError as err:
                    raise NotImplementedError(
                        f"Unable to convert column '{key}' from numpy 'U' string type "
                        "to fixed-length ASCII (np.dtype('S')). HDF5 does not support "
                        "numpy 'U' strings."
                    ) from err
                # keep track of the keys of the arrays that were originally unicode
                _unicode_keys.append(key)
            file.create_dataset(key, data=value)

        file.attrs["_unicode_keys"] = np.array(_unicode_keys, dtype="S")
        file.attrs["timekeys"] = np.array(self._timekeys, dtype="S")
        file.attrs["object"] = self.__class__.__name__

    @classmethod
    def from_hdf5(cls, file, *, _attrs: dict | None = None):
        r"""Loads the data object from an HDF5 file.

        Args:
            file: HDF5 file or group.

        .. note::
            This method will load all data in memory, if you would like to use lazy
            loading, call :meth:`LazyInterval.from_hdf5` instead.

        .. code-block:: python

            import h5py
            from torch_brain.data import Interval

            with h5py.File("data.h5", "r") as f:
                interval = Interval.from_hdf5(f)
        """
        # Data.from_hdf5 passes in the attrs it already read
        attrs = dict(file.attrs) if _attrs is None else _attrs
        _check_hdf5_object(attrs, cls.__name__)
        data = {}
        _unicode_keys = attrs["_unicode_keys"].astype(str).tolist()
        for key, value in file.items():
            data[key] = value[:]
            # if the values were originally unicode but stored as fixed length ASCII bytes
            if key in _unicode_keys:
                data[key] = data[key].astype("U")
        timekeys = attrs["timekeys"].astype(str).tolist()
        obj = cls(**data, timekeys=timekeys)

        return obj

    def __and__(self, other):
        """Intersection of two intervals.
        Only start/end times are considered for the intersection,
        and only start/end times are returned in the resulting Interval
        """
        if not self.is_disjoint():
            raise ValueError("left Interval object must be disjoint.")
        if not other.is_disjoint():
            raise ValueError("right Interval object must be disjoint.")
        if not self.is_sorted():
            raise ValueError("left Interval object must be sorted.")
        if not other.is_sorted():
            raise ValueError("right Interval object must be sorted.")

        _empty = np.array([], dtype=np.float64)

        if len(self) == 0 or len(other) == 0:
            return Interval(start=_empty, end=_empty)

        if len(self) == 1 and len(other) == 1:
            start = max(self.start[0], other.start[0])
            end = min(self.end[0], other.end[0])
            either_is_point = (
                self.start[0] == self.end[0] or other.start[0] == other.end[0]
            )
            if start < end or (start == end and either_is_point):
                return Interval(
                    start=np.array([start], dtype=np.float64),
                    end=np.array([end], dtype=np.float64),
                )
            return Interval(start=_empty, end=_empty)

        def _intersect_one(a, b):
            left = np.searchsorted(self.end, a, side="left")
            right = np.searchsorted(self.start, b, side="right")
            if left >= right:
                return None

            s = self.start[left:right].copy()
            e = self.end[left:right].copy()
            s[0] = max(s[0], a)
            e[-1] = min(e[-1], b)
            is_point_in_self = self.start[left:right] == self.end[left:right]
            keep = (s < e) | ((s == e) & (is_point_in_self | (a == b)))
            if not np.any(keep):
                return None
            return s[keep], e[keep]

        # This path is common during slicing where `other` is a single window.
        if len(other) == 1:
            overlap = _intersect_one(other.start[0], other.end[0])
            if overlap is None:
                return Interval(start=_empty, end=_empty)
            s, e = overlap
            return Interval(start=s, end=e)

        out_starts = []
        out_ends = []

        for j in range(len(other)):
            overlap = _intersect_one(other.start[j], other.end[j])
            if overlap is not None:
                s, e = overlap
                out_starts.append(s)
                out_ends.append(e)

        if not out_starts:
            return Interval(start=_empty, end=_empty)
        return Interval(start=np.concatenate(out_starts), end=np.concatenate(out_ends))

    def __or__(self, other):
        """Union of two intervals.
        Only start/end times are considered for the union,
        and only start/end times are returned in the resulting Interval
        """
        if not self.is_disjoint():
            raise ValueError("left Interval object must be disjoint.")
        if not other.is_disjoint():
            raise ValueError("right Interval object must be disjoint.")
        if not self.is_sorted():
            raise ValueError("left Interval object must be sorted.")
        if not other.is_sorted():
            raise ValueError("right Interval object must be sorted.")

        if len(self) == 0 and len(other) == 0:
            return Interval(start=np.array([]), end=np.array([]))

        all_starts = np.concatenate([self.start, other.start])
        all_ends = np.concatenate([self.end, other.end])
        order = np.argsort(all_starts, kind="stable")
        all_starts = all_starts[order]
        all_ends = all_ends[order]

        running_end = np.maximum.accumulate(all_ends)

        # Touching intervals (start == prev_end) should merge, so use >
        new_group = np.empty(len(all_starts), dtype=bool)
        new_group[0] = True
        new_group[1:] = all_starts[1:] > running_end[:-1]

        out_starts = all_starts[new_group]
        group_indices = np.nonzero(new_group)[0]
        group_last = np.empty_like(group_indices)
        group_last[:-1] = group_indices[1:] - 1
        group_last[-1] = len(all_starts) - 1
        out_ends = running_end[group_last]

        keep = out_starts <= out_ends
        return Interval(start=out_starts[keep], end=out_ends[keep])


def _validate_domain(domain: Interval) -> None:
    r"""Checks that a domain is a valid, sorted :obj:`Interval` without overlaps. Raises
    an error if invalid.

    Args:
        domain: The domain to check.
    """
    if not isinstance(domain, Interval):
        raise ValueError(f"domain must be an Interval object, got {type(domain)}.")

    domain.validate()

    if not domain.is_disjoint():
        raise ValueError("The domain intervals must not be overlapping.")

    if not domain.is_sorted():
        raise ValueError("The domain should be sorted.")


def _get_domain_gaps(
    domain: Interval, tolerance: float = _DOMAIN_TOLERANCE
) -> tuple[np.ndarray, np.ndarray]:
    r"""Returns the start and end times of the gaps before, between and after the
    intervals of a domain.

    Args:
        domain: A valid domain, i.e. sorted and without overlaps.
        tolerance: Time (in seconds) by which each domain interval is extended on both
            sides. Gaps that this closes are not returned. Defaults to
            :obj:`_DOMAIN_TOLERANCE`.

    Returns:
        A tuple of two numpy arrays: the start and end times of the gaps.
    """
    starts = np.append(-np.inf, domain.end + tolerance)
    ends = np.append(domain.start - tolerance, np.inf)
    is_gap = starts < ends
    gap_starts = starts[is_gap]
    gap_ends = ends[is_gap]
    return gap_starts, gap_ends


def _has_overlap(intervals: Interval, other: Interval) -> bool:
    r"""Returns :obj:`True` if any of the intervals overlap with any of the other ones, by
    more than :obj:`_DOMAIN_TOLERANCE`.

    Does not require intervals to be sorted.

    Args:
        intervals: The first set of intervals.
        other: The second set of intervals.
    """
    # the number of other intervals that start before each interval ends, but do not end
    # before it starts
    num_started = np.searchsorted(
        np.sort(other.start), intervals.end - _DOMAIN_TOLERANCE, side="left"
    )
    num_ended = np.searchsorted(
        np.sort(other.end), intervals.start + _DOMAIN_TOLERANCE, side="right"
    )
    return bool((num_started > num_ended).any())


def _is_within_domain(
    intervals: Interval, domain: Interval, tolerance: float = _DOMAIN_TOLERANCE
) -> bool:
    r"""Returns :obj:`True` if all intervals are entirely within the domain.

    Args:
        intervals: The intervals to check.
        domain: A valid domain, i.e. sorted and without overlaps.
        tolerance: Time (in seconds) by which intervals can extend outside of the
            domain. Defaults to :obj:`_DOMAIN_TOLERANCE`.

    Returns:
        :obj:`True` if all intervals are within the domain, :obj:`False` otherwise.
    """
    gap_starts, gap_ends = _get_domain_gaps(domain, tolerance)
    # an interval overlaps with a gap if more gaps start before its end, than end
    # before its start
    num_started = np.searchsorted(gap_starts, intervals.end, side="left")
    num_ended = np.searchsorted(gap_ends, intervals.start, side="right")
    is_within_domain = bool((num_started == num_ended).all())
    return is_within_domain


class LazyInterval(Interval):
    r"""Lazy variant of :obj:`Interval`. The data is not loaded until it is accessed.
    This class is meant to be used when the data is too large to fit in memory, and
    is intended to be intantiated via. :obj:`LazyInterval.from_hdf5`.

    .. note:: To access an attribute without triggering the in-memory loading use
        self.__dict__[key] otherwise using self.key or getattr(self, key) will trigger
        the lazy loading and will automatically convert the h5py dataset to a numpy
        array as well as apply any outstanding masks.
    """

    _lazy_ops: _LazyOps | _UnresolvedLazyOps
    _unicode_keys: list[str]

    def __init__(self, **kwargs):
        raise NotImplementedError(
            f"{self.__class__.__name__} cannot be constructed directly; use from_hdf5."
        )

    def _maybe_first_dim(self):
        """Return the length of the first dimension.

        .. note::
            This method *can* de-lazy ``self``. If a slice is waiting to be
            resolved, ``start`` is loaded through ``self.__getattribute__``,
            which may convert ``self`` to a non-lazy object.
        """
        if isinstance(self._lazy_ops, _UnresolvedLazyOps):
            # A slice is waiting to be resolved. We need to resolve it now
            # to get the first dimension.
            # Easiest way to do so is to just load `self.start`,
            # which would handle slice resolution in `__getattribute__`.
            return self.start.shape[0]

        # If some attributes have been loaded, then lazy ops have been
        # resolved. Shape of any loaded numpy array should work.
        for key in self.keys():
            value = self.__dict__[key]
            if isinstance(value, np.ndarray):
                return value.shape[0]

        # No array was loaded, check if the lazy ops already know the length
        first_dim = self._lazy_ops.maybe_first_dim()
        if first_dim is not None:
            return first_dim

        # otherwise nothing was loaded, return the first dim of the h5py dataset
        return self.__dict__["start"].shape[0]

    def __getattribute__(self, name):
        # intercept attribute calls
        # O(1) equivalent of `name in self.keys()`
        if not name.startswith("_") and name in self.__dict__:
            out = self.__dict__[name]

            if isinstance(out, h5py.Dataset):
                if not out.id.valid:
                    raise ValueError(f"Cannot load {name} as the dataset is closed.")

                self._resolve_unresolved_slice()
                assert isinstance(self._lazy_ops, _LazyOps)

                out = self._lazy_ops.apply(out, is_timekey=name in self._timekeys)

                if name in self._unicode_keys:
                    # convert back to unicode
                    out = out.astype("U")

                # store it
                self.__dict__[name] = out

            # If all attributes are loaded, we can remove the lazy flag
            all_loaded = all(
                isinstance(self.__dict__[key], np.ndarray) for key in self.keys()
            )
            if all_loaded:
                self.__class__ = Interval
                del self._lazy_ops, self._unicode_keys

            return out
        return super().__getattribute__(name)

    def select_by_mask(self, mask: ArrayLike):
        r"""Index all arrays with a boolean mask and return a copy.

        Lazy attributes will remain lazy, and masking will be applied
        to them upon access.

        Args:
            mask: Boolean array used for masking. The mask needs to be 1-dimensional,
                and of equal length as the object itself. Anything array-like (e.g. a
                list) is accepted and cast to a numpy array.
        """
        mask = np.asarray(mask)
        _validate_select_by_mask_input(mask, len(self))

        # During the len(self) call above, self could turn into a
        # non-lazy Interval. This needs special handling.
        if not isinstance(self, LazyInterval):
            # We are now non-lazy, so just use the `select_by_mask` of Interval.
            return self.select_by_mask(mask)

        # If _lazy_ops was a _UnresolvedLazyOps at the beginning,
        # then len(self) above call would have resolved it and converted to _LazyOps.
        assert isinstance(self._lazy_ops, _LazyOps)

        out = self.__class__.__new__(self.__class__)
        for key, value in self.__dict__.items():
            if key.startswith("_"):
                out.__dict__[key] = copy.deepcopy(value)
            elif isinstance(value, h5py.Dataset):
                # mask will be applied lazily on attribute access via _lazy_ops
                out.__dict__[key] = value
            elif isinstance(value, np.ndarray):
                out.__dict__[key] = value[mask].copy()
            else:
                raise RuntimeError(  # pragma: no cover
                    "Unknown state! Object has a non-private attribute that is neither "
                    "a np.ndarray, nor an h5py.Dataset"
                )

        out._lazy_ops = self._lazy_ops.narrow_mask(mask)

        # Masking an un-sorted array can make it sorted
        out._sorted = True if self._sorted is True else None
        return out

    def _resolve_unresolved_slice(self):
        """Turn ``unresolved_slice`` into indices, and load ``start`` and ``end``.

        .. note::
            This method loads ``start`` and ``end``, but can never de-lazy
            ``self``. This is because they are loaded via a ``self.__dict__``
            lookup and not through ``self.__getattribute__``.
        """
        if not isinstance(self._lazy_ops, _UnresolvedLazyOps):
            return

        start, end = self._lazy_ops.start, self._lazy_ops.end

        # todo confirm sorted
        # assert self.is_sorted()

        # anything that starts before the end of the slicing window
        start_arr = self.__dict__["start"][:]
        end_arr = self.__dict__["end"][:]
        idx_l = np.searchsorted(end_arr, start, side="right")

        # anything that will end after the start of the slicing window
        idx_r = np.searchsorted(start_arr, end)

        self._lazy_ops = self._lazy_ops.resolve(int(idx_l), int(idx_r))
        self.__dict__["start"] = self._lazy_ops.apply(start_arr, is_timekey=True)
        self.__dict__["end"] = self._lazy_ops.apply(end_arr, is_timekey=True)

    def slice(self, start: float, end: float, reset_origin: bool = True):
        r"""Returns a new :obj:`Interval` object that contains intervals overlapping
        with the window defined by the start and end times.

        An interval is included if it has any overlap with the slicing window. The end
        time is exclusive, so overlaps with only the end timepoint will not be included.

        If :obj:`reset_origin` is set to :obj:`True`, all time attributes will be
        updated to be relative to the new start time when the slice is applied.

        Args:
            start: Start time.
            end: End time.
            reset_origin: If :obj:`True`, all time attributes will be updated to be
                relative to the new start time when the slice is applied.
                Defaults to :obj:`True`.
        """
        out = self.__class__.__new__(self.__class__)
        out._unicode_keys = self._unicode_keys
        out._timekeys = self._timekeys

        shift = start if reset_origin else 0.0
        check_all_loaded = False
        start_loaded = not isinstance(self.__dict__["start"], h5py.Dataset)
        end_loaded = not isinstance(self.__dict__["end"], h5py.Dataset)
        if not (start_loaded or end_loaded):
            # This will result in an unresolved slice.
            out._lazy_ops = self._lazy_ops.narrow_time(start, end, shift)
            out.__dict__["start"] = self.__dict__["start"]
            out.__dict__["end"] = self.__dict__["end"]
            idx_l = idx_r = None
        else:
            lazy_ops = self._lazy_ops
            assert isinstance(lazy_ops, _LazyOps)

            # We know at least one of start/end is loaded.
            # Ensure that both of them loaded, otherwise they will go out of sync.
            # This can turn self into an (non-Lazy) Interval, which does not have
            # _lazy_ops. So, we use the `lazy_ops` cached above.
            self.start, self.end  # noqa: B018

            if not self.is_sorted():
                self.sort()

            start_arr, end_arr = self.__dict__["start"], self.__dict__["end"]
            idx_l = np.searchsorted(end_arr, start, side="right")
            idx_r = np.searchsorted(start_arr, end)

            out.__dict__["start"] = start_arr[idx_l:idx_r] - shift
            out.__dict__["end"] = end_arr[idx_l:idx_r] - shift
            out._lazy_ops = lazy_ops.narrow_index(int(idx_l), int(idx_r), shift)
            # Since we loaded start/end, that could have changed self to a non-lazy Interval.
            check_all_loaded = True

        for key in self.keys():
            if key not in ("start", "end"):
                value = self.__dict__[key]
                if isinstance(value, h5py.Dataset):
                    out.__dict__[key] = value
                else:
                    if idx_l is None:
                        out._resolve_unresolved_slice()
                        assert isinstance(out._lazy_ops, _LazyOps)
                        check_all_loaded = True
                        idx_l, idx_r = out._lazy_ops.start_end_idx
                        # loaded arrays in self are already masked
                        if self._lazy_ops.mask is not None:
                            idx_l = np.count_nonzero(self._lazy_ops.mask[:idx_l])
                            idx_r = np.count_nonzero(self._lazy_ops.mask[:idx_r])

                    out.__dict__[key] = value[idx_l:idx_r].copy()
                    if reset_origin and key in self._timekeys:
                        out.__dict__[key] = out.__dict__[key] - start

        if check_all_loaded:
            out.start  # noqa: B018  # TO DO: eventually change to an all_loaded check

        return out

    def _check_shapes(self) -> None:
        r"""Checks that all arrays and the pending selection are consistent, without
        loading anything."""
        lazy_ops = self._lazy_ops
        if isinstance(lazy_ops, _LazyOps):
            start_end_idx = lazy_ops.start_end_idx
        else:
            start_end_idx = None

        _check_lazy_element_shapes(
            {key: self.__dict__[key] for key in self.keys()},
            start_end_idx=start_end_idx,
            mask=lazy_ops.mask,
        )

    def validate(self) -> None:
        r"""Validates the object, raising errors if it is invalid.

        .. note:: This covers common problems, but cannot catch every possible issue.

        Resolves any pending slice, and loads start and end.
        """

        _check_unicode_keys(
            {key: self.__dict__[key] for key in self.keys()}, self._unicode_keys
        )

        # Check shapes before potentially loading start and end
        self._check_shapes()
        self._resolve_unresolved_slice()

        # Trigger de-lazying, if applicable
        self.start  # noqa: B018
        if isinstance(self, LazyInterval):
            super().validate()
        else:
            self.validate()

    def to_hdf5(self, file):
        raise NotImplementedError("Cannot save a lazy interval object to hdf5.")

    @classmethod
    def from_hdf5(cls, file, *, _attrs: dict | None = None):
        r"""Loads the data object from an HDF5 file.

        Args:
            file: HDF5 file or group.

        .. code-block:: python

            import h5py
            from torch_brain.data import ArrayDict

            with h5py
        """
        # Data.from_hdf5 passes in the attrs it already read
        attrs = dict(file.attrs) if _attrs is None else _attrs
        _check_hdf5_object(attrs, Interval.__name__)

        obj = cls.__new__(cls)

        missing_keys = ["start", "end"]
        for key, value in file.items():
            obj.__dict__[key] = value
            if key in missing_keys:
                missing_keys.remove(key)

        if len(missing_keys):
            raise KeyError(
                "HDF5 file missing keys required for a LazyInterval object: "
                f"{missing_keys}. Modifications to exported HDF5 files should "
                "be made with care to avoid breaking compatibility with torch_brain."
            )

        obj._unicode_keys = attrs["_unicode_keys"].astype(str).tolist()
        obj._timekeys = attrs["timekeys"].astype(str).tolist()
        obj._sorted = True
        obj._lazy_ops = _LazyOps()

        return obj
