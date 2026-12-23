from __future__ import annotations

import copy
import logging
import textwrap
import uuid
import warnings
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import h5py
import numpy as np

from .arraydict import ArrayDict, LazyArrayDict  # noqa: F401
from .interval import (
    _DOMAIN_TOLERANCE,
    Interval,
    LazyInterval,  # noqa: F401
    _has_overlap,
    _is_within_domain,
    _validate_domain,
)
from .irregular_ts import IrregularTimeSeries, LazyIrregularTimeSeries  # noqa: F401
from .regular_ts import LazyRegularTimeSeries, RegularTimeSeries  # noqa: F401
from .serialization import _DEFAULT_SERIALIZE_FN_MAP
from .utils import _check_hdf5_object, _size_repr

logger = logging.getLogger(__name__)


class Data:
    r"""A flexible container for other data objects such as
    :obj:`ArrayDict`, :obj:`RegularTimeSeries`, :obj:`IrregularTimeSeries`,
    and :obj:`Interval` objects, as well as nested :obj:`Data` objects and
    regular Python objects like scalars, strings, and numpy arrays.

    Args:
        **kwargs: Arbitrary attributes to attach to the data object (e.g.
            spikes, lfp, units, trials, metadata).
        domain: An :obj:`Interval` specifying time domain of the data object.
            If ``"auto"``, the domain is computed as the union of the domains
            of any time-based attributes, or set to :obj:`None` if there are no
            such attributes.
            Defaults to ``"auto"``.

    Example

    .. code-block:: pycon

        >>> import numpy as np
        >>> from torch_brain.data import (
        ...     ArrayDict,
        ...     IrregularTimeSeries,
        ...     RegularTimeSeries,
        ...     Interval,
        ...     Data,
        ... )

        >>> data = Data(
        ...     session_id="session_0",
        ...     spikes=IrregularTimeSeries(
        ...         timestamps=[0.1, 0.2, 0.3, 2.1, 2.2, 2.3],
        ...         unit_index=[0, 0, 1, 0, 1, 2],
        ...         waveforms=np.zeros((6, 48)),
        ...         domain=Interval(0., 3.),
        ...     ),
        ...     lfp=RegularTimeSeries(
        ...         raw=np.zeros((1000, 3)),
        ...         sampling_rate=250.,
        ...     ),
        ...     units=ArrayDict(
        ...         id=["unit01", "unit02", "unit03"],
        ...         brain_region=["M1", "M1", "PMd"],
        ...     ),
        ...     trials=Interval(
        ...         start=[0., 1., 2.],
        ...         end=[1., 2., 3.],
        ...         go_cue_time=[0.5, 1.5, 2.5],
        ...         drifting_gratings_dir=[0, 45, 90],
        ...     ),
        ...     drifting_gratings_imgs=np.zeros((8, 3, 32, 32)),
        ...     domain=Interval(0., 4.),
        ... )

        >>> data
        Data(
          session_id='session_0',
          spikes=IrregularTimeSeries(
            timestamps: array, shape=(6,), dtype=float64,
            unit_index: array, shape=(6,), dtype=int64,
            waveforms: array, shape=(6, 48), dtype=float64,
          ),
          lfp=RegularTimeSeries(
            raw: array, shape=(1000, 3), dtype=float64,
          ),
          units=ArrayDict(
            id: array, shape=(3,), dtype=<U6,
            brain_region: array, shape=(3,), dtype=<U3,
          ),
          trials=Interval(
            start: array, shape=(3,), dtype=float64,
            end: array, shape=(3,), dtype=float64,
            go_cue_time: array, shape=(3,), dtype=float64,
            drifting_gratings_dir: array, shape=(3,), dtype=int64,
          ),
          drifting_gratings_imgs: array, shape=(8, 3, 32, 32), dtype=float64,
        )

        >>> data.slice(1, 3)
        Data(
          session_id='session_0',
          spikes=IrregularTimeSeries(
            timestamps: array, shape=(3,), dtype=float64,
            unit_index: array, shape=(3,), dtype=int64,
            waveforms: array, shape=(3, 48), dtype=float64,
          ),
          lfp=RegularTimeSeries(
            raw: array, shape=(500, 3), dtype=float64,
          ),
          units=ArrayDict(
            id: array, shape=(3,), dtype=<U6,
            brain_region: array, shape=(3,), dtype=<U3,
          ),
          trials=Interval(
            start: array, shape=(2,), dtype=float64,
            end: array, shape=(2,), dtype=float64,
            go_cue_time: array, shape=(2,), dtype=float64,
            drifting_gratings_dir: array, shape=(2,), dtype=int64,
          ),
          drifting_gratings_imgs: array, shape=(8, 3, 32, 32), dtype=float64,
          absolute_start=1.0,
        )
    """

    _absolute_start = 0.0
    _domain = None
    _file: h5py.File | None = None

    def __init__(
        self,
        *,
        domain: Interval | Literal["auto"] | None = "auto",
        **kwargs,
    ):

        self._domain = self._resolve_domain(domain, **kwargs)

        for key, value in kwargs.items():
            setattr(self, key, value)

        # these variables will hold the original start and end times
        # and won't be modified when slicing
        # self.original_start = start
        # self.original_end = end

        # if any time-based attribute is present, start and end must be specified
        # todo check domain, also check when a new attribute is set

    def _check_domain(self) -> None:
        r"""Checks the validity of the domain, if there is one.

        Raises an error if invalid. Warns if the domain of any contained object is not within it.
        This is not an error, as it can be intentional.
        """
        if self._domain is None:
            return

        _validate_domain(self._domain)

        for key in self.keys():
            value = getattr(self, key)
            tolerance = _DOMAIN_TOLERANCE
            if isinstance(value, RegularTimeSeries):
                if value._maybe_first_dim() == 0:
                    continue  # empty slices have a placeholder domain
                # slicing shifts the domain to the next sample
                tolerance += 1 / value.sampling_rate
            elif not isinstance(value, (IrregularTimeSeries, Data)):
                continue

            if value.domain is not None and not _is_within_domain(
                value.domain, self._domain, tolerance
            ):
                logger.warning(
                    f"The domain of '{key}' extends beyond the domain of the data object. "
                    "This may be intentional."
                )

    def _check_split_domains(self) -> None:
        r"""Warns if any of the train, valid and test domains overlap, or are not within
        the domain of the data object. These are not errors, as they can be intentional."""
        splits = {
            key: getattr(self, key)
            for key in ("train_domain", "valid_domain", "test_domain")
            if isinstance(self.__dict__.get(key), Interval)
        }

        for key, split in splits.items():
            if self._domain is not None and not _is_within_domain(split, self._domain):
                logger.warning(f"{key} extends beyond the domain of the data object.")

        for (key, split), (other_key, other_split) in combinations(splits.items(), 2):
            if _has_overlap(split, other_split):
                logger.warning(
                    f"{key} and {other_key} overlap, which could leak data between splits."
                )

    def _resolve_domain(
        self, domain: Interval | Literal["auto"] | None = None, **kwargs
    ) -> Interval | None:

        if domain == "auto":
            # the domain is the union of the domains of the time-based attributes,
            # or None if there are no such attributes
            domain = None
            for value in kwargs.values():
                if isinstance(value, Interval):
                    value_domain = value
                elif isinstance(value, (IrregularTimeSeries, RegularTimeSeries, Data)):
                    value_domain = value.domain
                else:
                    continue

                if value_domain is not None:
                    if domain is None:
                        domain = Interval([], [])
                    domain = domain | value_domain

        if domain is not None and not isinstance(domain, Interval):
            raise ValueError("domain must be an Interval object or None.")

        return domain

    def __setattr__(self, name, value):
        if name != "_domain" and (
            (
                isinstance(value, (IrregularTimeSeries, RegularTimeSeries, Interval))
                and self.domain is None
            )
            or (
                isinstance(value, Data)
                and self.domain is None
                and value.domain is not None
            )
        ):
            raise ValueError(
                f"Data object must have a domain if it contains a time-based attribute "
                f"({name})."
            )
        super().__setattr__(name, value)

    if TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any: ...

    @property
    def domain(self):
        r"""Returns the domain of the data object."""
        return self._domain

    @property
    def start(self):
        r"""Returns the start time of the data object."""
        return self.domain.start[0] if self.domain is not None else None

    @property
    def end(self):
        r"""Returns the end time of the data object."""
        return self.domain.end[-1] if self.domain is not None else None

    @property
    def absolute_start(self):
        r"""Returns the start time of this slice relative to the original start time.
        Should be 0. if the data object has not been sliced.

        Example

        .. code-block:: pycon

            >>> from torch_brain.data import Data
            >>> data = Data(domain=Interval(0., 4.))

            >>> data.absolute_start
            0.0

            >>> data = data.slice(1, 3)
            >>> data.absolute_start
            1.0

            >>> data = data.slice(0.4, 1.4)
            >>> data.absolute_start
            1.4
        """
        return self._absolute_start if self.domain is not None else None

    def slice(self, start: float, end: float, reset_origin: bool = True):
        r"""Returns a new :obj:`Data` object that contains the data between the start
        and end times. This method will slice all time-based attributes that are present
        in the data object.

        Args:
            start: Start time.
            end: End time.
            reset_origin: If :obj:`True`, all time attributes will be updated to be
                relative to the new start time. Defaults to :obj:`True`.
        """
        if self.domain is None:
            raise ValueError(
                "Data object does not contain any time-based attributes, "
                "and can thus not be sliced."
            )

        out = self.__class__.__new__(self.__class__)

        for key, value in self.__dict__.items():
            # todo update domain
            if key in ("_domain", "_file"):
                pass
            elif isinstance(
                value, (IrregularTimeSeries, RegularTimeSeries, Interval)
            ) or (isinstance(value, Data) and value.domain is not None):
                out.__dict__[key] = value.slice(start, end, reset_origin)
            else:
                out.__dict__[key] = copy.copy(value)

        # update domain
        out._domain = copy.copy(self._domain) & Interval(start, end)
        if reset_origin:
            out._domain.start -= start
            out._domain.end -= start

            # update slice start time
            out._absolute_start = self._absolute_start + start

        return out

    def select_by_interval(self, interval: Interval):
        r"""Return a new :obj:`IrregularTimeSeries` object where all timestamps are
        within the interval.

        Args:
            interval: Interval object.
        """
        if self.domain is None:
            raise ValueError(
                "Data object does not contain any time-based attributes, "
                "and can thus not be sliced."
            )

        out = self.__class__.__new__(self.__class__)

        for key, value in self.__dict__.items():
            # todo update domain
            if key in ("_domain", "_file"):
                pass
            elif isinstance(
                value, (IrregularTimeSeries, RegularTimeSeries, Interval)
            ) or (isinstance(value, Data) and value.domain is not None):
                if isinstance(value, RegularTimeSeries):
                    value = value.to_irregular()
                out.__dict__[key] = value.select_by_interval(interval)
            else:
                out.__dict__[key] = copy.copy(value)

        out._domain = self._domain & interval
        return out

    def __repr__(self) -> str:
        cls = self.__class__.__name__

        info = ""
        for key, value in self.__dict__.items():
            if key in ("_domain", "_file"):
                pass
            elif isinstance(value, (ArrayDict, Data)):
                add = key + "=" + repr(value) + ",\n"
                info = info + textwrap.indent(add, "  ")
            elif value is not None:
                _key = "absolute_start" if key == "_absolute_start" else key
                info = info + _size_repr(_key, value, indent=2) + ",\n"
        info = info.rstrip()
        return f"{cls}(\n{info}\n)"

    def to_dict(self) -> dict[str, Any]:
        r"""Returns a dictionary of stored key/value pairs."""
        out_dict = {k: v for k, v in self.__dict__.items() if k != "_file"}
        return copy.deepcopy(out_dict)

    def to_hdf5(
        self,
        file: h5py.File | h5py.Group,
        serialize_fn_map: dict[type, Callable] | None = None,
    ):
        r"""Saves the data object to an HDF5 file. This method will also call the
        ``to_hdf5`` method of all contained data objects, so that the entire data
        object is saved to the HDF5 file, i.e. no need to call ``to_hdf5`` for each
        contained data object.

        Args:
            file: An open :class:`h5py.File` (or :class:`h5py.Group`) to write into.
            serialize_fn_map: Optional dictionary mapping a Python type to a callable
                that serializes values of that type into an `HDF5-compatible object
                <https://docs.h5py.org/en/latest/faq.html#what-datatypes-are-supported>`_.
                Use this for attributes whose types are not natively supported by
                HDF5. If :obj:`None`, the map returned by
                :func:`~torch_brain.data.get_default_serialize_fn_map` is used.
                Defaults to :obj:`None`.

        Example

        .. code-block:: python

            import h5py
            from torch_brain.data import Data
            data = Data(...)  # doctest: +SKIP
            with h5py.File("data.h5", "w") as f:  # doctest: +SKIP
                data.to_hdf5(f)
        """
        if serialize_fn_map is None:
            serialize_fn_map = _DEFAULT_SERIALIZE_FN_MAP

        for key in self.keys():
            value = getattr(self, key)
            if isinstance(value, (Data, ArrayDict)):
                grp = file.create_group(key)
                if isinstance(value, Data):
                    value.to_hdf5(grp, serialize_fn_map=serialize_fn_map)
                else:
                    value.to_hdf5(grp)
            elif isinstance(value, np.ndarray):
                # todo add warning if array is too large
                # recommend using ArrayDict
                file.create_dataset(key, data=value)
            elif value is not None:
                # each attribute should be small (generally < 64k)
                # there is no partial I/O; the entire attribute must be read
                value = _serialize(value, serialize_fn_map=serialize_fn_map)
                file.attrs[key] = value

        if self._domain is not None:
            grp = file.create_group("domain")
            self._domain.to_hdf5(grp)

        file.attrs["object"] = "Data"
        file.attrs["absolute_start"] = self._absolute_start

    @classmethod
    def from_hdf5(
        cls,
        file: h5py.File | h5py.Group,
        lazy: bool = True,
        *,
        _attrs: dict | None = None,
    ):
        r"""Loads the data object from an HDF5 file. This method will also call the
        `from_hdf5` method of all contained data objects, so that the entire data object
        is loaded from the HDF5 file, i.e. no need to call `from_hdf5` for each contained
        data object.

        Args:
            file: HDF5 file.

        Example

        .. code-block:: python

            import h5py  # doctest: +SKIP
            from torch_brain.data import Data  # doctest: +SKIP
            with h5py.File("data.h5", "r") as f:  # doctest: +SKIP
                data = Data.from_hdf5(f)
        """
        # check that the file is read-only
        if isinstance(file, h5py.File):
            assert file.mode == "r", "File must be opened in read-only mode."

        attrs = dict(file.attrs) if _attrs is None else _attrs
        _check_hdf5_object(attrs, "Data")

        data = {}
        for key, value in file.items():
            if isinstance(value, h5py.Group):
                # read the group's attrs once and hand them to its from_hdf5
                group_attrs = dict(value.attrs)
                class_name = group_attrs["object"]
                if lazy and class_name != "Data":
                    group_cls = globals()[f"Lazy{class_name}"]
                else:
                    group_cls = globals()[class_name]
                if class_name == "Data":
                    data[key] = group_cls.from_hdf5(
                        value, lazy=lazy, _attrs=group_attrs
                    )
                else:
                    data[key] = group_cls.from_hdf5(value, _attrs=group_attrs)
            else:
                # if array, it will be loaded no matter what, always prefer ArrayDict
                data[key] = value[:]

        for key, value in attrs.items():
            if key == "object" or key == "absolute_start":
                continue
            data[key] = value

        obj = cls(**data)

        # restore the absolute start time
        obj._absolute_start = attrs["absolute_start"]

        if lazy and isinstance(file, h5py.File):
            obj._file = file

        return obj

    @property
    def file(self) -> h5py.File | None:
        r"""The underlying HDF5 file handle, or ``None`` if no file
        is open. Only set when the object was created via :meth:`load` or
        :meth:`from_hdf5` with ``lazy=True``."""
        return self._file

    @classmethod
    def load(cls, path: Path | str, lazy: bool = True) -> Data:
        r"""Loads the :class:`Data` object from an HDF5 file (``.h5`` format).

        When ``lazy=True`` (default), the underlying HDF5 file remains open and
        data is loaded on demand. The caller is responsible for closing the file
        handle when done, either by calling :meth:`close` or by using the
        context manager protocol.

        When ``lazy=False``, all data is read into memory immediately and the
        file is closed before returning.

        Args:
            path: The file path to the HDF5 file containing the :class:`Data` object.
            lazy: If True (default), load contained objects in lazy mode
                (using LazyArrayDict, LazyRegularTimeSeries, etc.); if False,
                read all data immediately into memory.

        Returns:
            Data: The loaded :class:`Data` object from the HDF5 file.

        Example

        .. code-block:: python

            from torch_brain.data import Data
            # lazy with context manager (recommended)
            with Data.load("data.h5") as data:  # doctest: +SKIP
                ...

            # lazy with explicit close
            data = Data.load("data.h5")  # doctest: +SKIP
            ...  # doctest: +SKIP
            data.close()  # doctest: +SKIP

            # non-lazy (no close needed)
            data = Data.load("data.h5", lazy=False)  # doctest: +SKIP
        """
        file = h5py.File(path)
        try:
            obj = cls.from_hdf5(file, lazy=lazy)
        except Exception:
            file.close()
            raise

        if not lazy:
            file.close()

        return obj

    def close(self, strict: bool = False):
        r"""Close the file-handle that was opened for lazy-loading.
        Any lazy attributes that have not been materialized will become invalid.

        Args:
            strict: If ``True``, raise an error when no open file handle
                is present. Default ``False``.

        """
        if self._file is not None:
            self._file.close()
            self._file = None
            return

        if strict:
            raise RuntimeError("No file handle is open")

    def save(self, path: Path | str, validate: bool = True):
        r"""Saves the data object to an HDF5 file (``.h5`` format) at the given path.

        If no file extension is provided, the default extension ".h5" is added.

        The data object is first validated with :meth:`validate`. If it is invalid, an
        error is raised and nothing is written. If saving fails for any other reason, any
        existing file at the given path is left unchanged.

        Args:
            path: Destination file path
            validate: If True (default), validate the data object before saving.

        Example

        .. code-block:: python

            from torch_brain.data import Data  # doctest: +SKIP
            data = Data(...)  # doctest: +SKIP
            data.save("data.h5")  # doctest: +SKIP
        """

        if validate:
            self.validate()

        path = Path(path)

        if path.suffix == "":
            path = path.with_suffix(".h5")
            logger.warning(
                f"No file extension provided for saving data. Using: {path}."
            )

        # Write to a temporary file first, so a failed save attempt does not leave
        # behind an incomplete file or damage an existing file.
        path = path.resolve()
        tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with h5py.File(tmp_path, "w") as f:
                self.to_hdf5(f)
            tmp_path.replace(path)
        except Exception:
            logger.error(f"Saving failed. No data was written to {path}.")
            raise
        finally:
            tmp_path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def set_train_domain(self, interval: Interval):
        """Deprecated no-op retained for backward compatibility."""
        warnings.warn(
            "set_train_domain() is being deprecated and will be removed in a future version. "
            "Please directly set the train_domain attribute of this Data object.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.train_domain = interval

    def set_valid_domain(self, interval: Interval):
        """Deprecated no-op retained for backward compatibility."""
        warnings.warn(
            "set_valid_domain() is being deprecated and will be removed in a future version. "
            "Please directly set the valid_domain attribute of this Data object.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.valid_domain = interval

    def set_test_domain(self, interval: Interval):
        """Deprecated no-op retained for backward compatibility."""
        warnings.warn(
            "set_test_domain() is being deprecated and will be removed in a future version. "
            "Please directly set the test_domain attribute of this Data object.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.test_domain = interval

    def _check_for_data_leakage(self, *args, **kwargs):
        """Deprecated no-op retained for backward compatibility.

        The ``_check_for_data_leakage`` method no longer performs any validation.
        Actual data leakage checks should be performed by the sampler.
        """
        warnings.warn(
            "_check_for_data_leakage() is being deprecated and will be removed in a future version. ",
            DeprecationWarning,
            stacklevel=2,
        )
        return True

    def keys(self) -> list[str]:
        r"""Returns a list of all attribute names."""
        return list(filter(lambda x: not x.startswith("_"), self.__dict__))

    def __contains__(self, key: str) -> bool:
        r"""Returns :obj:`True` if the attribute :obj:`key` is present in the
        data."""
        return key in self.keys()

    def _resolve_to_parent(self, path: str):
        """Walk all but the last component of a dot-separated path.

        Returns:
            tuple: ``(parent_object, last_attribute_name)``

        Raises:
            AttributeError: If any intermediate component cannot be resolved.
        """
        components = path.split(".")
        obj = self
        for c in components[:-1]:
            try:
                obj = getattr(obj, c)
            except AttributeError as err:
                raise AttributeError(
                    f"Could not resolve {path} in data (specifically, at level {c})"
                ) from err
        return obj, components[-1]

    def get_nested_attribute(self, path: str) -> Any:
        r"""Return the value of a nested attribute specified by its dot-separated path.

        Args:
            path: Nested attribute path (dot-separated).

        Returns:
            The value of the attribute at the end of the path.

        Raises:
            AttributeError: If any component of the path cannot be resolved.

        Example

        .. code-block:: pycon

            >>> import numpy as np
            >>> from torch_brain.data import Data, IrregularTimeSeries, Interval
            >>> data = Data(
            ...     spikes=IrregularTimeSeries(
            ...         timestamps=[0.1, 0.2, 0.3],
            ...         unit_index=[0, 0, 1],
            ...         waveforms=np.zeros((3, 2)),
            ...         domain=Interval(0., 1.),
            ...     ),
            ...     domain=Interval(0., 1.),
            ... )

            >>> for attr in ["timestamps", "unit_index", "waveforms"]:
            ...     print(attr, data.get_nested_attribute(f"spikes.{attr}"))
            timestamps [0.1 0.2 0.3]
            unit_index [0 0 1]
            waveforms [[0. 0.]
             [0. 0.]
             [0. 0.]]
        """
        obj, attr = self._resolve_to_parent(path)
        try:
            return getattr(obj, attr)
        except AttributeError as err:
            raise AttributeError(
                f"Could not resolve {path} in data (specifically, at level {attr})"
            ) from err

    def set_nested_attribute(self, path: str, value: Any) -> Data:
        r"""Set a nested attribute specified by its dot-separated path, modifying
        the object in place.

        Example

        .. code-block:: python

            data.set_nested_attribute("session.subject.age", 5)  # doctest: +SKIP
            data.set_nested_attribute("spikes.unit_index", remapped_units)  # doctest: +SKIP

        Args:
            path: Nested attribute path (dot-separated).
            value: The value to set for the attribute.

        Returns:
            Data: self with the updated nested attribute.

        Raises:
            AttributeError: If any component of the path cannot be resolved.
        """
        obj, attr = self._resolve_to_parent(path)
        setattr(obj, attr, value)
        return self

    def has_nested_attribute(self, path: str) -> bool:
        """Return :obj:`True` if the dot-separated path resolves to an existing attribute.

        Example

        .. code-block:: python

            if data.has_nested_attribute("spikes.waveforms"):  # doctest: +SKIP
                process(data.spikes.waveforms)

        .. note::
            Uses ``__dict__`` rather than ``getattr`` at each level of the path
            traversal to avoid two side-effects:

            - ``getattr`` on a lazy object (e.g. :obj:`LazyIrregularTimeSeries`)
              would materialize the underlying h5py dataset into a NumPy array as
              a side-effect of the existence check.
            - ``getattr`` would invoke computed properties such as
              :attr:`RegularTimeSeries.timestamps`, incorrectly reporting them as
              stored attributes when they are not.

        Args:
            path: Nested attribute path (dot-separated).

        Returns:
            bool: :obj:`True` if the attribute exists, :obj:`False` otherwise.
        """
        if not path:
            return False

        current_obj = self
        attribute_names = path.split(".")

        for name in attribute_names:
            try:
                current_obj = current_obj.__dict__[name]
            except KeyError:
                return False

        return True

    def delete_nested_attribute(self, path: str):
        r"""Delete a nested attribute specified by its dot-separated path, modifying
        the object in place.

        Example

        .. code-block:: python

            for path in ["spikes.waveforms", "lfp.raw"]:  # doctest: +SKIP
                if data.has_nested_attribute(path):
                    data.delete_nested_attribute(path)

        Args:
            path: Nested attribute path (dot-separated).

        Raises:
            AttributeError: If any component of the path cannot be resolved, or
                if the target attribute is protected.
        """
        obj, attr = self._resolve_to_parent(path)
        try:
            delattr(obj, attr)
        except AttributeError as err:
            raise AttributeError(
                f"Could not resolve {path} in data (specifically, at level {attr})"
            ) from err

    def __copy__(self):
        # create a shallow copy of the object
        # the full skeleton of the Data object, i.e. including all ArrayDict children,
        # will be copied. However, the data itself (np.ndarray, etc.) will not be
        # copied.
        cls = self.__class__
        result = cls.__new__(cls)
        for k, v in self.__dict__.items():
            if isinstance(v, ArrayDict):
                setattr(result, k, copy.copy(v))
            else:
                setattr(result, k, v)
        return result

    def __deepcopy__(self, memo):
        # create a deep copy of the object
        # h5py objects will not be deepcopied, we only allow read-only access to the
        # HDF5 file, so this should not be an issue.
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if isinstance(v, (h5py.Dataset, h5py.File)):
                # open files cannot be deepcopied
                setattr(result, k, v)
            else:
                setattr(result, k, copy.deepcopy(v, memo))
        return result

    def materialize(self) -> Data:
        r"""Materializes the data object in place, i.e., loads into memory all of the data
        that is still referenced in the HDF5 file."""
        for key in self.keys():
            # simply access all attributes to trigger the lazy loading
            if isinstance(getattr(self, key), (Data, ArrayDict)):
                getattr(self, key).materialize()

        if self.domain is not None:
            self.domain.materialize()

        return self

    def validate(self) -> None:
        r"""Validates the data object, raising error if it is invalid.

        .. note:: This covers common problems, but cannot catch every possible issue.

        Any pending slices of lazy Interval and IrregularTimeSeries objects are
        resolved, and certain components are materialized in the process:
        - start and end for Interval objects
        - timestamps for IrregularTimeSeries

        .. note::
            A warning is logged if the domain of a contained object is not within the
            domain of the data object, as this may be intentional. This is not checked
            for :obj:`Interval` objects, as slicing keeps intervals that only partially
            overlap with the slice.

            A warning is also logged if the train, valid and test domains overlap, or
            are not within the domain of the data object.

            The values of other time-based attributes (:obj:`timekeys`) are not checked.
            These must be absolute times in seconds, on the same clock as the rest of
            the data.
        """

        for key in self.keys():
            if isinstance(getattr(self, key), (Data, ArrayDict)):
                getattr(self, key).validate()

        self._check_domain()
        self._check_split_domains()


def _serialize(
    elem,
    serialize_fn_map: dict[type, Callable] | None = None,
):
    r"""
    General serialization function that handles object types that are not supported
    by hdf5. The function also opens function registry to deal with specific element
    types through `serialize_fn_map`. This function will automatically be applied to
    elements in a nested sequence structure.

    Args:
        elem: a single element to be serialized.
        serialize_fn_map: Optional dictionary mapping from element type to the
            corresponding serialize function. If the element type isn't present in this
            dictionary, it will be skipped and the element will be returned as is.
    """
    elem_type = type(elem)

    if serialize_fn_map is not None:
        if elem_type in serialize_fn_map:
            return serialize_fn_map[elem_type](elem, serialize_fn_map=serialize_fn_map)

        for object_type in serialize_fn_map:
            if isinstance(elem, object_type):
                return serialize_fn_map[object_type](
                    elem, serialize_fn_map=serialize_fn_map
                )

    if isinstance(elem, (list, tuple)):
        return elem_type(
            [_serialize(e, serialize_fn_map=serialize_fn_map) for e in elem]
        )

    # element does not need to be seralized, or type not supported
    return elem
