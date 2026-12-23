from __future__ import annotations

import copy
import logging
from typing import Literal

import h5py
import numpy as np
import pandas as pd

from ._lazy_ops import _LazyOps, _UnresolvedLazyOps
from .arraydict import ArrayDict
from .interval import (
    _DOMAIN_TOLERANCE,
    Interval,
    _get_domain_gaps,
    _validate_domain,
)
from .typing import ArrayLike
from .utils import (
    _check_hdf5_object,
    _check_lazy_element_shapes,
    _check_timekeys,
    _check_unicode_keys,
    _validate_select_by_mask_input,
)


class IrregularTimeSeries(ArrayDict):
    r"""An irregular time series is defined by a set of timestamps and a set of
    attributes that must share the same first dimension as the timestamps.
    This data object is ideal for event-based data as well as irregularly sampled time
    series.

    Args:
        timestamps: an array-like of timestamps of shape (N,).
        timekeys: a list of strings that specify which attributes are time-based
            attributes. This ensures that these attributes are updated appropriately
            when slicing. :obj:`"timestamps"` is always included.
        domain: an :obj:`Interval` object that defines the domain over which the
            timeseries is defined. If set to :obj:`"auto"`, the domain will be
            automatically the interval defined by the minimum and maximum timestamps.
            (default `"auto"`)
        **kwargs: array-like objects (e.g. numpy arrays, lists or tuples) that share
            the same first dimension N. Each value is cast to a numpy array internally.

    .. note::
        All time-based attributes are expected to be absolute times in seconds. They
        must be on the same clock as the rest of the data, since slicing may shift
        them to the new start time. Validation will probably not catch this type of error.

    Example

    .. code-block:: pycon

        >>> import numpy as np
        >>> from torch_brain.data import IrregularTimeSeries

        >>> spikes = IrregularTimeSeries(
        ...     unit_index=[0, 0, 1, 0, 1, 2],
        ...     timestamps=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        ...     waveforms=np.zeros((6, 48)),
        ... )

        >>> spikes
        IrregularTimeSeries(
          timestamps: array, shape=(6,), dtype=float64,
          unit_index: array, shape=(6,), dtype=int64,
          waveforms: array, shape=(6, 48), dtype=float64,
        )

        >>> spikes.domain.start, spikes.domain.end
        (array([0.1]), array([0.6]))

        >>> spikes.keys()
        ['timestamps', 'unit_index', 'waveforms']

        >>> spikes.is_sorted()
        True

        >>> slice_of_spikes = spikes.slice(0.2, 0.5)
        >>> slice_of_spikes
        IrregularTimeSeries(
          timestamps: array, shape=(3,), dtype=float64,
          unit_index: array, shape=(3,), dtype=int64,
          waveforms: array, shape=(3, 48), dtype=float64,
        )

        >>> slice_of_spikes.domain.start, slice_of_spikes.domain.end
        (array([0.]), array([0.3]))

        >>> slice_of_spikes.timestamps
        array([0. , 0.1, 0.2])
    """

    _sorted: bool | None = None
    _timekeys: list[str]
    _domain: Interval

    def __init__(
        self,
        timestamps: ArrayLike,
        *,
        timekeys: list[str] | None = None,
        domain: Interval | Literal["auto"] = "auto",
        **kwargs: ArrayLike,
    ):
        super().__init__(timestamps=timestamps, **kwargs)

        self._init_timekeys(timekeys)
        self.domain = domain

    @property
    def domain(self):
        r"""The time domain over which the time series is defined. Usually a single
        interval, but could also be a set of intervals."""
        return self._domain

    def timekeys(self):
        r"""Returns a list of all time-based attributes."""
        return self._timekeys

    def register_timekey(self, timekey: str):
        r"""Registers a new time-based attribute.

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
        if name == "timestamps":
            raise AttributeError(
                f"Cannot delete 'timestamps' from {self.__class__.__name__}."
            )

        super().__delattr__(name)
        if name in self._timekeys:
            self._timekeys.remove(name)

    def __setattr__(self, name, value):
        if name == "domain":
            domain = self._resolve_domain(value)
            object.__setattr__(self, "_domain", domain)
            return

        super().__setattr__(name, value)

        if name == "timestamps":
            self._check_timestamps()
            self._sorted = None

    def _init_timekeys(self, timekeys: list[str] | None) -> None:
        r"""Initializes the time keys for the time series.

        Args:
            timekeys: A list of time-based attribute names.
        """

        if timekeys is None:
            timekeys = []
        if "timestamps" not in timekeys:
            timekeys.append("timestamps")

        for key in timekeys:
            if key not in self.keys():
                raise ValueError(f"Time attribute {key} does not exist.")

        self._timekeys = timekeys

    def _resolve_domain(self, domain: Interval | Literal["auto"] = "auto") -> Interval:
        r"""Returns a resolved domain for the time series.

        Args:
            domain: The domain over which the time series is defined. If set to
                :obj:`"auto"`, the domain will be the interval defined by the minimum
                and maximum timestamps.

        Returns:
            An :obj:`Interval` object that defines the domain over which the
            timeseries is defined.
        """

        if domain == "auto":
            domain = Interval(
                start=self._maybe_start(),
                end=self._maybe_end(),
            )
        else:
            if not isinstance(domain, Interval):
                raise ValueError(
                    f"domain must be an Interval object or 'auto', got {type(domain)}."
                )

            if not domain.is_disjoint():
                raise ValueError("The domain intervals must not be overlapping.")

            if not domain.is_sorted():
                domain.sort()

        return domain

    def _check_domain(self) -> None:
        r"""Checks the validity of the domain attribute. Raises an error if invalid."""
        _validate_domain(self._domain)

    def _check_timestamps_in_domain(self) -> None:
        r"""Checks that all timestamps are within the domain. Raises an error if not.

        Domain ends are inclusive here, since an :obj:`"auto"` domain ends at the last
        timestamp.
        """
        timestamps = self.timestamps
        if not self.is_sorted():
            timestamps = np.sort(timestamps)

        # Count the timestamps in each of the gaps outside of the domain
        gap_starts, gap_ends = _get_domain_gaps(self._domain)
        first_idx = np.searchsorted(timestamps, gap_starts, side="right")
        last_idx = np.searchsorted(timestamps, gap_ends, side="left")
        num_outside = (last_idx - first_idx).sum()

        if num_outside > 0:
            raise ValueError(
                f"{num_outside} out of {len(timestamps)} timestamps are outside of the "
                "domain."
            )

    def _check_timestamps(self) -> None:
        r"""Checks the validity of the timestamps attribute. Raises an error if invalid."""
        value = self.__dict__["timestamps"]
        if value.ndim != 1:
            raise ValueError("timestamps must be 1D.")
        if np.isnan(value).any():
            raise ValueError("timestamps cannot contain NaNs.")
        if value.dtype != np.float64:
            logging.warning(
                f"{'timestamps'} is of type {value.dtype} not of type float64."
            )

    def is_sorted(self):
        r"""Returns :obj:`True` if the timestamps are sorted."""
        # check if we already know that the sequence is sorted
        # if lazy loading, we'll have to skip this check
        if self._sorted is None:
            self._sorted = bool((self.timestamps[1:] >= self.timestamps[:-1]).all())
        return self._sorted

    def _maybe_start(self) -> float:
        r"""Returns the start time of the time series. If the time series is not sorted,
        the start time is the minimum timestamp."""
        if self.is_sorted():
            return np.float64(self.timestamps[0])
        else:
            return np.float64(self.timestamps.min())

    def _maybe_end(self) -> float:
        r"""Returns the end time of the time series. If the time series is not sorted,
        the end time is the maximum timestamp."""
        if self.is_sorted():
            return np.float64(self.timestamps[-1])
        else:
            return np.float64(self.timestamps.max())

    def sort(self):
        r"""Sorts the timestamps, and reorders the other attributes accordingly.
        This method is applied in place."""
        if not self.is_sorted():
            sorted_indices = np.argsort(self.timestamps, kind="stable")
            for key in self.keys():
                self.__dict__[key] = self.__dict__[key][sorted_indices]
        self._sorted = True

    def slice(self, start: float, end: float, reset_origin: bool = True):
        r"""Returns a new :obj:`IrregularTimeSeries` object that contains the data
        between the start and end times. The end time is exclusive, the slice will
        only include data in :math:`[\textrm{start}, \textrm{end})`.

        If :obj:`reset_origin` is :obj:`True`, all time attributes are updated to
        be relative to the new start time. The domain is also updated accordingly.

        .. warning::
            If the time series is not sorted, it will be automatically sorted in place.

        Args:
            start: Start time.
            end: End time.
            reset_origin: If :obj:`True`, all time attributes will be updated to be
                relative to the new start time. Defaults to :obj:`True`.
        """
        if not self.is_sorted():
            logging.warning("Time series is not sorted, sorting before slicing.")
            self.sort()

        idx_l = np.searchsorted(self.timestamps, start)
        idx_r = np.searchsorted(self.timestamps, end)

        out = self.__class__.__new__(self.__class__)

        # private attributes
        out._timekeys = self._timekeys
        out._sorted = True  # we know the sequence is sorted
        out._domain = self._domain & Interval(start=start, end=end)
        if reset_origin:
            out._domain._shift(start)

        # array attributes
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

        Note:
            This will not update the domain, as it is unclear how to resolve the
            domain when the mask is applied. If you wish to update the domain, you
            should do so manually.
        """
        out = super().select_by_mask(mask)
        # Un-sorted arrays can become sorted after masking
        out._sorted = True if self._sorted is True else None
        return out

    def select_by_interval(self, interval: Interval):
        r"""Return a new :obj:`IrregularTimeSeries` object where all timestamps are
        within the interval. For each interval, the end time is exclusive, the selection
        will only include data in :math:`[\textrm{start}, \textrm{end})`.

        Args:
            interval: Interval object.
        """

        timestamps = self.timestamps

        sorted_indices = None
        if not self.is_sorted():
            sorted_indices = np.argsort(timestamps, kind="stable")
            timestamps = timestamps[sorted_indices]

        idx_l = np.searchsorted(timestamps, interval.start)
        idx_r = np.searchsorted(timestamps, interval.end)

        mask = np.zeros(len(timestamps), dtype=bool)
        for i in range(len(interval)):
            mask[idx_l[i] : idx_r[i]] = True

        if sorted_indices is not None:
            inverse_sorted_indices = np.argsort(sorted_indices, kind="stable")
            mask = mask[inverse_sorted_indices]

        out = self.select_by_mask(mask)
        out._domain = out._domain & interval
        return out

    def validate(self) -> None:
        r"""Validates the time series, raising errors if the object is invalid.

        .. note:: This covers common problems, but cannot catch every possible issue.
        """

        self._check_domain()
        self._check_timestamps()

        _check_timekeys(
            {key: self.__dict__[key] for key in self.keys()},
            self._timekeys,
            required=["timestamps"],
        )

        if self._sorted:
            is_not_sorted = (np.diff(self.timestamps) < 0).any()
            if is_not_sorted:
                raise ValueError("Timestamps are not sorted, but _sorted is True.")

        self._check_shapes()
        self._check_timestamps_in_domain()

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        domain: str | Interval = "auto",
        unsigned_to_long: bool = True,
    ):
        r"""Create an :obj:`IrregularTimeseries` object from a pandas DataFrame.
        The dataframe must have a timestamps column, with the name :obj:`"timestamps"`
        (use `pd.Dataframe.rename` if needed).

        The columns in the DataFrame are converted to arrays when possible, otherwise
        they will be skipped.

        Args:
            df: DataFrame.
            unsigned_to_long: Whether to automatically convert unsigned
              integers to int64 dtype. Defaults to :obj:`True`.
            domain: The domain over which the time
                series is defined. If set to :obj:`"auto"`, the domain will be
                automatically the interval defined by the minimum and maximum
                timestamps. Defaults to :obj:`"auto"`.
        """
        if "timestamps" not in df.columns:
            raise ValueError("Column 'timestamps' not found in dataframe.")

        return super().from_dataframe(
            df,
            unsigned_to_long=unsigned_to_long,
            domain=domain,
        )

    def to_hdf5(self, file):
        r"""Saves the data object to an HDF5 file.

        Args:
            file: HDF5 file.

        .. warning::
            If the time series is not sorted, it will be automatically sorted in place.

        .. code-block:: python

            import h5py
            from torch_brain.data import IrregularTimeseries

            data = IrregularTimeseries(
                unit_index=[0, 0, 1, 0, 1, 2],
                timestamps=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                waveforms=np.zeros((6, 48)),
            )

            with h5py.File("data.h5", "w") as f:
                data.to_hdf5(f)
        """
        if not self.is_sorted():
            logging.warning("Time series is not sorted, sorting before saving to h5.")
            self.sort()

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

        # in case we want to do lazy loading, we need to store some map to the
        # irregularly sampled timestamps
        # we use a 1 second resolution
        grid_timestamps = np.arange(
            self.domain.start[0],
            self.domain.end[-1] + 1.0,
            1.0,
            dtype=np.float64,
        )
        file.create_dataset(
            "timestamp_indices_1s",
            data=np.searchsorted(self.timestamps, grid_timestamps),
        )

        # domain is of type Interval
        grp = file.create_group("domain")
        self.domain.to_hdf5(grp)

        # save other private attributes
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
            loading, call :meth:`LazyIrregularTimeSeries.from_hdf5` instead.

        .. code-block:: python

            import h5py
            from torch_brain.data import IrregularTimeSeries

            with h5py.File("data.h5", "r") as f:
                data = IrregularTimeSeries.from_hdf5(f)
        """
        # Data.from_hdf5 passes in the attrs it already read
        attrs = dict(file.attrs) if _attrs is None else _attrs
        _check_hdf5_object(attrs, cls.__name__)

        _unicode_keys = attrs["_unicode_keys"].astype(str).tolist()

        data = {}
        for key, value in file.items():
            # skip timestamp_indices_1s since we're not lazy loading here
            if key not in ["timestamp_indices_1s", "domain"]:
                data[key] = value[:]
                # if the values were originally unicode but stored as fixed length ASCII bytes
                if key in _unicode_keys:
                    data[key] = data[key].astype("U")

        timekeys = attrs["timekeys"].astype(str).tolist()
        domain = Interval.from_hdf5(file["domain"])

        obj = cls(**data, timekeys=timekeys, domain=domain)
        # only sorted data could be saved to hdf5, so we know it's sorted
        obj._sorted = True

        return obj


class LazyIrregularTimeSeries(IrregularTimeSeries):
    r"""Lazy variant of :obj:`IrregularTimeSeries`. The data is not loaded until it is
    accessed. This class is meant to be used when the data is too large to fit in
    memory, and is intended to be intantiated via.
    :obj:`LazyIrregularTimeSeries.from_hdf5`.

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
            resolved, ``timestamps`` is loaded through ``self.__getattribute__``,
            which may convert ``self`` to a non-lazy object.
        """
        if len(self.keys()) == 0:
            return None
        else:
            if isinstance(self._lazy_ops, _UnresolvedLazyOps):
                # A slice is waiting to be resolved. We need to resolve it now
                # to get the first dimension.
                # Easiest way to do so is to just load `self.timestamps`,
                # which would handle slice resolution in `__getattribute__`.
                return self.timestamps.shape[0]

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
            return self.__dict__["timestamps"].shape[0]

    def __getattribute__(self, name):
        # intercept attribute calls
        # O(1) equivalent of `name in self.keys()`
        if not name.startswith("_") and name in self.__dict__:
            # out could either be a numpy array or a reference to a h5py dataset
            # if is not loaded, now is the time to load it and apply any outstanding
            # slicing or masking.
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

                # store it in memory now that it is loaded
                self.__dict__[name] = out

            # if all attributes are loaded, we can remove the lazy flag
            all_loaded = all(
                isinstance(self.__dict__[key], np.ndarray) for key in self.keys()
            )
            if all_loaded:
                # simply change classes
                self.__class__ = IrregularTimeSeries
                # delete unnecessary attributes
                del self._lazy_ops, self._unicode_keys
                if hasattr(self, "_timestamp_indices_1s"):
                    del self._timestamp_indices_1s, self._timestamp_indices_1s_t0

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
        # non-lazy IrregularTimeSeries. This needs special handling.
        if not isinstance(self, LazyIrregularTimeSeries):
            # We are now non-lazy, so just use the `select_by_mask` of IrregularTimeSeries.
            return self.select_by_mask(mask)

        # If _lazy_ops was a _UnresolvedLazyOps at the beginning,
        # then len(self) above call would have resolved it and converted to _LazyOps.
        assert isinstance(self._lazy_ops, _LazyOps)  # here only for type-narrowing.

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
        """Turn ``unresolved_slice`` into indices, and load ``timestamps``.

        .. note::
            This method loads ``timestamps``, but can never de-lazy ``self``.
            This is because ``timestamps`` are loaded via a ``self.__dict__``
            lookup and not through ``self.__getattribute__``.
        """
        if not isinstance(self._lazy_ops, _UnresolvedLazyOps):
            return

        start, end = self._lazy_ops.start, self._lazy_ops.end
        t0 = self._timestamp_indices_1s_t0
        last = len(self._timestamp_indices_1s) - 1

        idx_l = self._timestamp_indices_1s[
            np.clip(np.floor(start - t0), 0, last).astype(int)
        ]
        idx_r = self._timestamp_indices_1s[
            np.clip(np.ceil(end - t0), 0, last).astype(int)
        ]

        timestamps = self.__dict__["timestamps"][idx_l:idx_r]

        idx_dl = np.searchsorted(timestamps, start)
        idx_dr = np.searchsorted(timestamps, end)
        timestamps = timestamps[idx_dl:idx_dr]

        self._lazy_ops = self._lazy_ops.resolve(idx_l + idx_dl, idx_l + idx_dr)

        # Apply remaining lazy ops to timestamps (mask and time shift).
        if self._lazy_ops.mask is not None:
            timestamps = timestamps[self._lazy_ops.mask]
        self.__dict__["timestamps"] = timestamps - self._lazy_ops.time_shift

    def slice(self, start: float, end: float, reset_origin: bool = True):
        out = self.__class__.__new__(self.__class__)
        out._unicode_keys = self._unicode_keys
        out._timekeys = self._timekeys

        out._domain = self._domain & Interval(start=start, end=end)
        if reset_origin:
            out._domain._shift(start)

        shift = start if reset_origin else 0.0
        check_all_loaded = False
        if isinstance(self.__dict__["timestamps"], h5py.Dataset):
            # lazy loading, we will only resolve timestamps if an attribute is accessed
            out._lazy_ops = self._lazy_ops.narrow_time(start, end, shift)
            out.__dict__["timestamps"] = self.__dict__["timestamps"]
            out._timestamp_indices_1s = self._timestamp_indices_1s
            out._timestamp_indices_1s_t0 = self._timestamp_indices_1s_t0
            idx_l = idx_r = None
        else:
            assert self.is_sorted(), "Time series is not sorted, cannot slice."
            assert isinstance(self._lazy_ops, _LazyOps)

            timestamps = self.timestamps
            idx_l = int(np.searchsorted(timestamps, start))
            idx_r = int(np.searchsorted(timestamps, end))

            out.__dict__["timestamps"] = timestamps[idx_l:idx_r] - shift
            out._lazy_ops = self._lazy_ops.narrow_index(idx_l, idx_r, shift)

        for key in self.keys():
            if key != "timestamps":
                value = self.__dict__[key]
                if isinstance(value, h5py.Dataset):
                    out.__dict__[key] = value
                else:
                    if idx_l is None:  # means the slice is unresolved.
                        # a loaded array needs slicing, so resolve the slice now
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
            out.timestamps  # noqa: B018  # TO DO: eventually change to an all_loaded check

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

    def _check_timestamp_indices_1s(self) -> None:
        r"""Checks that timestamp_indices_1s are valid, and correctly index into the
        timestamps. Raises an error if not.

        This temporarily loads all of the timestamps in the file, even if a slice or mask
        is pending. It can only be called while ``timestamps`` is not loaded.
        """

        if not isinstance(self.__dict__["timestamps"], h5py.Dataset):
            raise ValueError(
                "Cannot check timestamp_indices_1s once timestamps are loaded."
            )

        if isinstance(self.__dict__["_timestamp_indices_1s"], h5py.Dataset):
            self.__dict__["_timestamp_indices_1s"] = self.__dict__[
                "_timestamp_indices_1s"
            ][:]

        timestamp_indices_1s = self.__dict__["_timestamp_indices_1s"]

        ndim = timestamp_indices_1s.ndim
        if ndim != 1:
            raise ValueError(
                f"timestamp_indices_1s must be 1-dimensional, but got {ndim}-dimensional array."
            )

        if timestamp_indices_1s.min() < 0:
            raise ValueError(
                f"timestamp_indices_1s contains negative indices (min index: {timestamp_indices_1s.min()})."
            )

        timestamps_len = self.__dict__["timestamps"].shape[0]
        if timestamp_indices_1s.max() > timestamps_len:
            raise ValueError(
                f"timestamp_indices_1s contains indices that are out of bounds. "
                f"(max index is {timestamp_indices_1s.max()}, but timestamps has length "
                f"{timestamps_len})."
            )

        if not np.all(np.diff(timestamp_indices_1s) >= 0):
            raise ValueError("timestamp_indices_1s must be sorted in ascending order.")

        # Each index should be for the first timestamp at or after the grid time, but
        # rounding errors can place a timestamp on either side of it.
        timestamps = self.__dict__["timestamps"][:]
        grid = self._timestamp_indices_1s_t0 + np.arange(len(timestamp_indices_1s))
        min_idx = np.searchsorted(timestamps, grid - _DOMAIN_TOLERANCE, side="left")
        max_idx = np.searchsorted(timestamps, grid + _DOMAIN_TOLERANCE, side="right")
        is_correct = (min_idx <= timestamp_indices_1s) & (
            timestamp_indices_1s <= max_idx
        )
        if not is_correct.all():
            raise ValueError("timestamp_indices_1s does not match the timestamps.")

        if max_idx[-1] < timestamps_len:
            raise ValueError("timestamp_indices_1s does not cover all timestamps.")

    def validate(self) -> None:
        r"""Validates the object, raising errors if it is invalid.

        .. note:: This covers common problems, but cannot catch every possible issue.

        Resolves any pending slice, and loads timestamps.
        """

        _check_unicode_keys(
            {key: self.__dict__[key] for key in self.keys()}, self._unicode_keys
        )

        # Check shapes before potentially loading timestamps
        self._check_shapes()
        if isinstance(self.__dict__["timestamps"], h5py.Dataset):
            self._check_timestamp_indices_1s()
        self._resolve_unresolved_slice()

        # Trigger de-lazying, if applicable
        self.timestamps  # noqa: B018
        if isinstance(self, LazyIrregularTimeSeries):
            super().validate()
        else:
            self.validate()

    def to_hdf5(self, file):
        raise NotImplementedError("Cannot save a lazy array dict to hdf5.")

    @classmethod
    def from_hdf5(cls, file, *, _attrs: dict | None = None):
        r"""Loads the data object from an HDF5 file.

        Args:
            file: HDF5 file or group.

        .. code-block:: python

            import h5py
            from torch_brain.data import ArrayDict

            with h5py.File("data.h5", "r") as f:
                data = ArrayDict.from_hdf5(f)
        """
        # Data.from_hdf5 passes in the attrs it already read
        attrs = dict(file.attrs) if _attrs is None else _attrs
        _check_hdf5_object(attrs, IrregularTimeSeries.__name__)

        obj = cls.__new__(cls)

        missing_keys = ["timestamps", "domain", "timestamp_indices_1s"]
        for key, value in file.items():
            if key == "domain":
                obj.__dict__["_domain"] = Interval.from_hdf5(file[key])
            elif key == "timestamp_indices_1s":
                obj.__dict__["_timestamp_indices_1s"] = value[:]
            else:
                obj.__dict__[key] = value
            if key in missing_keys:
                missing_keys.remove(key)

        if len(missing_keys):
            raise KeyError(
                "HDF5 file missing keys required for a LazyIrregularTimeSeries "
                f"object: {missing_keys}. Modifications to exported HDF5 files should "
                "be made with care to avoid breaking compatibility with torch_brain."
            )

        # time of timestamp_indices_1s[0]
        obj._timestamp_indices_1s_t0 = float(obj._domain.start[0])
        obj._unicode_keys = attrs["_unicode_keys"].astype(str).tolist()
        obj._timekeys = attrs["timekeys"].astype(str).tolist()
        obj._sorted = True
        obj._lazy_ops = _LazyOps()

        return obj
