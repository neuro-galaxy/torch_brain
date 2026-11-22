from collections.abc import Mapping, Sequence
from typing import Any

import h5py
import numpy as np


class DeferredH5Dataset:
    r"""Reference to an HDF5 dataset that is only opened when first needed.

    Lazy objects store one of these for every attribute that has not been loaded
    yet. Opening an :obj:`h5py.Dataset` costs ~20 µs, so opening all of them in
    ``from_hdf5`` dominated loading objects with many attributes, even when only
    a few were ever read. Supports the subset of the :obj:`h5py.Dataset` API the
    lazy classes use: indexing, ``shape``, ``dtype`` and ``len()``.
    """

    # no __slots__: Data.has_nested_attribute walks __dict__, as on h5py.Dataset

    def __init__(self, group: h5py.Group, name: str):
        self._group = group
        self._name = name
        self._dataset = None

    @property
    def dataset(self) -> h5py.Dataset:
        if self._dataset is None:
            # low-level open: ~2x faster than group[name]
            dsid = h5py.h5d.open(self._group.id, self._name.encode("utf-8"))
            self._dataset = h5py.Dataset(dsid)
        return self._dataset

    @property
    def valid(self) -> bool:
        """Whether the file holding this dataset is still open."""
        return bool(self._group.id.valid)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def __len__(self) -> int:
        return len(self.dataset)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.dataset.shape

    @property
    def dtype(self) -> np.dtype:
        return self.dataset.dtype

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        # read-only reference into an open file: share it, like h5py.Dataset
        return self

    def __repr__(self) -> str:
        if not self.valid:
            return f'<DeferredH5Dataset "{self._name}" (file closed)>'
        if self._dataset is None:
            # printing should not open the dataset
            return f'<DeferredH5Dataset "{self._name}" (not opened)>'
        return f"<DeferredH5Dataset of {self._dataset!r}>"


def _size_repr(key: Any, value: Any, indent: int = 0, first_dim: int = None) -> str:
    pad = " " * indent
    if isinstance(value, np.ndarray):
        out = f": array, shape={value.shape}, dtype={value.dtype}"
    elif isinstance(value, DeferredH5Dataset):
        shape = value.shape
        if first_dim is not None:
            if first_dim > shape[0]:
                raise ValueError(
                    f"first_dim ({first_dim}) is greater than the dataset's first dimension ({shape[0]})."
                )
            shape = tuple([int(first_dim), *shape[1:]])
        out = f": lazy array, shape={shape}, dtype={value.dtype}"
    elif isinstance(value, str):
        out = f"='{value}'"
    elif isinstance(value, Sequence):
        out = f": sequence, length={len(value)}"
    elif isinstance(value, Mapping) and len(value) == 0:
        out = "={}"
    elif (
        isinstance(value, Mapping)
        and len(value) == 1
        and not isinstance(list(value.values())[0], Mapping)
    ):
        lines = [_size_repr(k, v, 0, first_dim) for k, v in value.items()]
        out = "={ " + ", ".join(lines) + " }"
    elif isinstance(value, Mapping):
        lines = [_size_repr(k, v, indent + 2, first_dim) for k, v in value.items()]
        out = "={\n" + ",\n".join(lines) + "\n" + pad + "}"
    else:
        out = f"={value}"
    key = str(key).replace("'", "")
    return f"{pad}{key}{out}"


def _validate_select_by_mask_input(mask, length):
    if not isinstance(mask, np.ndarray):
        raise ValueError("mask must be a numpy array (bool, 1D)")
    if mask.ndim != 1:
        raise ValueError(f"mask must be 1D, got {mask.ndim}D mask")
    if mask.dtype != bool:
        raise ValueError(f"mask must be boolean, got {mask.dtype}")

    if len(mask) != length:
        raise ValueError(
            f"mask length {len(mask)} does not match object length ({length})"
        )


def _check_hdf5_object(attrs: Mapping, expected: str) -> None:
    r"""Raises a :obj:`ValueError` if the HDF5 group's ``object`` attribute does not
    match the expected class name."""
    found = attrs.get("object")
    if found is None:
        raise ValueError(
            f"HDF5 group has no 'object' attribute, expected a {expected} object."
        )
    if found != expected:
        raise ValueError(
            f"HDF5 group contains data for a {found} object, expected {expected}."
        )
