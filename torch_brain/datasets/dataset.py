import copy
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from typing_extensions import Self

from torch_brain.data import Data, Interval
from torch_brain.utils import np_string_prefix


@dataclass
class DatasetIndex:
    r"""Index for accessing a specific time interval of a recording within a :class:`Dataset`.

    Args:
        recording_id: The unique identifier for the recording to access.
        start: Start time of the interval (in seconds or appropriate time units).
        end: End time of the interval (in seconds or appropriate time units).
        _namespace: Optional namespace prefix for attribute namespacing. Used internally by
            :class:`torch_brain.datasets.NestedDataset` to handle nested namespaced attributes.
    """

    recording_id: str
    start: float
    end: float
    _namespace: str = ""


class Dataset(torch.utils.data.Dataset):
    r"""PyTorch Dataset for loading time-slices of neural data recordings from HDF5 files.

    The dataset can be indexed by a :class:`DatasetIndex` object, which contains a
    recording id and a start and end times.

    This definition is a deviation from the standard PyTorch Dataset definition,
    In this case, the Dataset by itself does not provide you with samples, but rather the
    means to flexibly work and access complete recordings.
    Within this framework, it is the job of the sampler to provide the indices that
    are used to slice the dataset into samples (see Samplers).

    The lazy loading is done both in:
        - time: only the requested time interval is loaded, without having to load the entire
          recording into memory, and
        - attributes: attributes are not loaded until they are requested, this is useful when
          only a small subset of the attributes are actually needed.

    Args:
        dataset_dir: Path to the directory containing HDF5 recording files.
        recording_ids: Optional list of recording IDs to include. These correspond to the
            filenames of the HDF5 files in the dataset directory. If ``None``, all
            ``*.h5`` files in the dataset directory will be used.
        transform: Optional transform to apply to each data sample.
        keep_files_open: If ``True``, keeps HDF5 files open in memory for faster
            access. If ``False``, files are opened on-demand. Default is ``True``.
        namespace_attributes: List of nested attribute paths (e.g., "session.id")
            that should be namespaced when loading recordings in a :class:`NestedDataset`
            situation. See Namespacing_. No namespacing performed if set to ``None``.

    Subclassing:
        Users are encouraged to subclass :class:`Dataset` and optionally override:

        - :meth:`get_recording_hook` to run light-weight custom post-processing on recordings
          just before :meth:`get_recording` returns.
        - :meth:`get_sampling_intervals` to customize how time-domain intervals are computed.
        - :meth:`apply_namespace` to change how namespacing is applied to attributes. See Namespacing_.

    .. _Namespacing:

    Namespacing:
        When operating under a :class:`NestedDataset`,
        *"namespacing"* automatically prefixes attribute values (e.g., `session.id`, `subject.id`)
        with the dataset name to avoid naming collisions when combining multiple datasets.
        The list of attributes that are to be namespaced can be set with ``namespace_attributes``.

        Example: With the ``namespace_attributes=["session.id", "subject.id"]``, say you create a nested dataset
        with two datasets named ``ds1`` and ``ds2``. Now, when you load a recording from
        ``ds1``, the recording's ``session.id`` and ``subject.id`` attributes will be
        prefixed with ``ds1/``.

        Subclasses can override :meth:`apply_namespace` to customize how a namespace is applied.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        recording_ids: list[str] | None = None,
        transform: Callable | None = None,
        keep_files_open: bool = True,
        namespace_attributes: list[str] | None = None,
    ):

        dataset_dir = Path(dataset_dir)

        if recording_ids is None:
            recording_ids = [x.stem for x in dataset_dir.glob("*.h5")]
            if len(recording_ids) == 0:
                raise ValueError(f"No recordings found at {dataset_dir}")
        self._recording_ids = sorted(set(recording_ids))

        fpaths = {r: dataset_dir / f"{r}.h5" for r in self.recording_ids}
        missing_files = [str(p) for p in fpaths.values() if not p.exists()]
        if missing_files:
            raise FileNotFoundError(
                f"The following recording files do not exist: {missing_files}"
            )

        if keep_files_open:
            self._data_objects = {
                r: Data.from_hdf5(h5py.File(fpaths[r])) for r in self.recording_ids
            }
        else:
            self._filepaths = fpaths

        self.transform = transform
        self.namespace_attributes = namespace_attributes

    @property
    def recording_ids(self) -> list[str]:
        """Sorted list of recording IDs in the dataset."""
        return self._recording_ids

    def select_recordings(self, recording_ids: Iterable[str]) -> Self:
        """Return a new dataset with only the given recordings.

        The returned dataset is a shallow copy of this dataset, with recordings limited
        to ``recording_ids``. Attributes computed in ``__init__`` are copied as is, and
        not recomputed.

        For example, to split a dataset by recording:

        .. code-block:: python

            ds = Dataset(...)
            val_rids = ds.recording_ids[:10]
            train_ds = ds.drop_recordings(val_rids)
            val_ds = ds.select_recordings(val_rids)

        Args:
            recording_ids: IDs of the recordings to keep.

        Returns:
            A new dataset containing only ``recording_ids``.

        Raises:
            ValueError: If any of the ``recording_ids`` are not in this dataset.
        """
        selected = self._validate_recording_ids(recording_ids)
        ds = copy.copy(self)
        ds._recording_ids = sorted(selected)
        if hasattr(self, "_data_objects"):
            ds._data_objects = {r: self._data_objects[r] for r in ds._recording_ids}
        else:
            ds._filepaths = {r: self._filepaths[r] for r in ds._recording_ids}
        return ds

    def drop_recordings(self, recording_ids: Iterable[str]) -> Self:
        """Return a new dataset without the given recordings.

        The returned dataset is a shallow copy of this dataset with ``recording_ids``
        removed. Attributes computed in ``__init__`` are copied as is, and not recomputed.

        Args:
            recording_ids: IDs of the recordings to leave out.

        Returns:
            A new dataset containing all recordings except ``recording_ids``.

        Raises:
            ValueError: If any of the ``recording_ids`` are not in this dataset.
        """
        dropped = self._validate_recording_ids(recording_ids)
        return self.select_recordings(
            [r for r in self.recording_ids if r not in dropped]
        )

    def _validate_recording_ids(self, recording_ids: Iterable[str]) -> set[str]:
        if isinstance(recording_ids, str):
            raise TypeError("recording_ids must be a list of recording IDs, not a str")
        unique_ids = set(recording_ids)
        unknown = sorted(unique_ids - set(self.recording_ids))
        if unknown:
            raise ValueError(f"Recordings not found in the dataset: {unknown}")
        return unique_ids

    def get_recording(self, recording_id: str, _namespace: str = "") -> Data:
        """Get lazy-loaded :class:`torch_brain.data.Data` object for a recording.

        Args:
            recording_id: The ID of the recording to load (same as from :meth:`recording_ids`).
            _namespace: Optional namespace prefix to apply to attributes.

        Returns:
            Lazy :class:`torch_brain.data.Data` object containing the full recording.
        """
        if hasattr(self, "_data_objects"):
            data = copy.deepcopy(self._data_objects[recording_id])
        else:
            fpath = self._filepaths[recording_id]
            data = Data.from_hdf5(h5py.File(fpath))

        self.get_recording_hook(data)
        if _namespace:
            self.apply_namespace(data, _namespace + "/")
        return data

    def __getitem__(self, index: DatasetIndex) -> Data:
        """Get a time-sliced sample from the dataset.

        If a transform was provided during construction, it will be applied to the sliced sample
        before returning.

        Args:
            index: Container for the recording ID and time interval.

        Returns:
            :class:`torch_brain.data.Data` object containing the sliced time interval, optionally transformed.
        """
        data = self.get_recording(index.recording_id, index._namespace)
        sample = data.slice(index.start, index.end)
        if self.transform is not None:
            sample = self.transform(sample)
        return sample

    def get_sampling_intervals(self, *args, **kwargs) -> dict[str, Interval]:
        """Returns a dictionary of sampling intervals for each recording.
        This represents the intervals that can be sampled from each session.

        This dictionary will be used by ``torch_brain``'s
        :ref:`Samplers <samplers_ref>` to know where to sample from.

        The default method returns intervals containing the entire domain of each
        recording. This behavior can be overridden by subclasses to give out
        custom sampling intervals.

        Returns:
            Dictionary mapping recording IDs to their time domain intervals.
        """
        return {rid: self.get_recording(rid).domain for rid in self.recording_ids}

    def apply_namespace(self, data: Data, namespace: str) -> Data:
        """Apply a namespace prefix to specified nested attributes in the data.

        This method modifies the data object in place by prepending the namespace
        to string attributes or string arrays specified in :attr:`namespace_attributes`.

        Can be overridden by subclasses to apply the namespace in a custom way.

        Args:
            data: The Data object to modify.
            namespace: The namespace prefix to prepend (e.g., "experiment1/").

        Returns:
            The modified :class:`torch_brain.data.Data` object (same instance, modified in place).
        """
        if not self.namespace_attributes:
            return data

        for attrib in self.namespace_attributes:
            value = data.get_nested_attribute(attrib)
            if isinstance(value, str):
                value = namespace + value
            elif isinstance(value, np.ndarray) and value.ndim == 1:
                value = np_string_prefix(namespace, value.astype(str))
            else:
                raise TypeError(
                    f"Attribute '{attrib}' is of unsupported type: {type(value)}. "
                    "Expected str or np.ndarray of shape (N,)."
                )
            data.set_nested_attribute(attrib, value)

        return data

    def get_recording_hook(self, data: Data) -> None:
        """Hook method called after loading a recording in :meth:`get_recording`.

        Subclasses can override this method to perform custom processing
        on recordings after they are loaded but before they are returned.

        Args:
            data: The Data object that was just loaded.
        """
        pass

    def __repr__(self) -> str:
        cls = self.__class__.__name__
        n_rec = len(self.recording_ids)
        attrs = []
        if self.transform is not None:
            attrs.append(f"transform={self.transform}")
        return f"{cls}(n_recordings={n_rec}{', ' if attrs else ''}{', '.join(attrs)})"
