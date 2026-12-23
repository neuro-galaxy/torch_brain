from collections.abc import Mapping, Sequence
from typing import Any

import h5py
import numpy as np


def _size_repr(key: Any, value: Any, indent: int = 0, first_dim: int = None) -> str:
    pad = " " * indent
    if isinstance(value, np.ndarray):
        out = f": array, shape={value.shape}, dtype={value.dtype}"
    elif isinstance(value, h5py.Dataset):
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


def _validate_select_by_mask_input(mask: np.ndarray, length: int) -> None:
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


def _check_element_shapes(shape_dict: Mapping[str, Sequence[int]]) -> None:
    r"""Checks that all elements in the shape_dict share the same first dimension.

    Args:
        shape_dict: A dictionary mapping element names to their shapes.
    """

    try:
        first_dims = {shape[0] for shape in shape_dict.values()}

    except IndexError:
        names = [name for name, shape in shape_dict.items() if len(shape) == 0]
        raise ValueError(
            "Expected elements to have at least 1 dimension, but found "
            f"{len(names)} 0-dimensional elements: {names}."
        ) from None  # Suppress the context of the IndexError

    if len(first_dims) > 1:
        if len(shape_dict) == 2:
            first_obj, second_obj = shape_dict.items()

            raise ValueError(
                f"First dimensions of elements are inconsistent: {first_obj[1]} ({first_obj[0]}) "
                f"and {second_obj[1]} ({second_obj[0]})."
            )

        dims = [shape[0] for shape in shape_dict.values()]
        standard = max(dims, key=dims.count)
        mismatched = [
            f"{name} ({shape[0]})"
            for name, shape in shape_dict.items()
            if shape[0] != standard
        ]

        raise ValueError(
            f"First dimensions of elements are inconsistent. The most common is {standard}, "
            f"but these differ: ({', '.join(mismatched)})."
        )


def _check_unicode_keys(
    arrays: Mapping[str, np.ndarray | h5py.Dataset], unicode_keys: Sequence[str]
) -> None:
    r"""Checks that all unicode keys exist and are strings.

    String elements do not have to be in the unicode keys, as these may have originally
    been arrays of bytes.

    Args:
        arrays: A dictionary mapping element names to loaded or file-backed arrays.
        unicode_keys: The names of the elements that are unicode once loaded.
    """
    for key in unicode_keys:
        if key not in arrays:
            raise ValueError(f"Unicode attribute {key} does not exist.")
        dtype = arrays[key].dtype
        if dtype.kind != "U" and h5py.check_string_dtype(dtype) is None:
            raise ValueError(
                f"Unicode attribute {key} must contain strings, but is {dtype}."
            )


def _check_timekeys(
    arrays: Mapping[str, np.ndarray | h5py.Dataset],
    timekeys: Sequence[str],
    required: Sequence[str],
) -> None:
    r"""Checks that all time keys exist and are numeric, and that none are missing.

    Args:
        arrays: A dictionary mapping element names to loaded or file-backed arrays.
        timekeys: The names of the time-based elements.
        required: The names of the elements that must be in the time keys.
    """
    for key in required:
        if key not in timekeys:
            raise ValueError(f"'{key}' must be a time attribute, but is not.")

    for key in timekeys:
        if key not in arrays:
            raise ValueError(f"Time attribute {key} does not exist.")
        dtype = arrays[key].dtype
        if dtype.kind not in "iuf":  # signed and unsigned integers, and floats
            raise ValueError(f"Time attribute {key} must be numeric, but is {dtype}.")


def _check_lazy_element_shapes(
    arrays: Mapping[str, np.ndarray | h5py.Dataset],
    start_end_idx: tuple[int, int] | None = None,
    mask: np.ndarray | None = None,
) -> None:
    r"""Checks that the arrays of a lazy object, and its pending selection, are consistent.

    Arrays that are not loaded yet still have the length of the file, whereas loaded
    arrays already have the selection ``ds[start_idx:end_idx][mask]`` applied to them.
    The two groups are checked separately, and then against each other given pending
    slice and mask selections.

    Args:
        arrays: A dictionary mapping element names to loaded or file-backed arrays.
        start_end_idx: Pending (start_idx, end_idx) selection. Defaults to :obj:`None`.
        mask: Pending boolean mask over ``start_idx:end_idx``. Defaults to :obj:`None`.
    """
    unloaded = {k: v.shape for k, v in arrays.items() if isinstance(v, h5py.Dataset)}
    loaded = {k: v.shape for k, v in arrays.items() if k not in unloaded}

    _check_element_shapes(unloaded)
    _check_element_shapes(loaded)

    if not unloaded:
        return

    num_selected = next(iter(unloaded.values()))[0]
    if start_end_idx is not None:
        start_idx, end_idx = start_end_idx
        if not 0 <= start_idx <= end_idx <= num_selected:
            raise ValueError(
                f"Pending slice ({start_idx}, {end_idx}) is out of bounds for elements "
                f"of length {num_selected}."
            )
        num_selected = end_idx - start_idx
    if mask is not None:
        _validate_select_by_mask_input(mask, num_selected)
        num_selected = int(np.count_nonzero(mask))

    if loaded:
        num_loaded = next(iter(loaded.values()))[0]
        if num_loaded != num_selected:
            raise ValueError(
                f"First dimensions of elements are inconsistent: loaded elements "
                f"{list(loaded)} have length {num_loaded}, but elements that are not "
                f"loaded yet {list(unloaded)} will have length {num_selected}."
            )
