from collections.abc import Mapping, Sequence
from typing import Any

import h5py
import numpy as np


def _convert_timekey_data_to_float64_array(data: np.ndarray, name: str) -> np.ndarray:
    r"""Convert time-based data to a float64 array, refusing values it would round.

    Some values cannot be represented exactly as float64, e.g. integers beyond
    :math:`\pm 2^{53}`, or extended-precision ``np.longdouble`` values on platforms
    that support them. To catch these, the converted array is cast back to the
    input dtype and compared with the input. A mismatch raises an error.

    Args:
        data: Time values to convert.
        name: Name of the time-based attribute, used in the error message.

    Returns:
        Input data as a float64 array, returned as is if it already was one.

    Raises:
        ValueError: If any value of ``data`` changes when converted to float64.
    """

    data = np.asarray(data)
    if data.dtype == np.float64:
        return data

    converted = data.astype(np.float64)

    with np.errstate(invalid="ignore"):
        round_trip = converted.astype(data.dtype)
    mismatch = (round_trip != data) & ~np.isnan(converted)
    if mismatch.any():
        raise ValueError(
            f"Time attribute '{name}' has values that cannot be represented exactly "
            "as float64 (e.g., integers beyond ±2**53 or extended-precision floats). "
            "Convert the data to float64 seconds before adding it as a timekey."
        )

    return converted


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
