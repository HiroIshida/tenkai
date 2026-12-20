"""Shared validation for native runtime arguments."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from tenkai.modeling.resolved import ControlJoint


def check_count(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= value < 2**32:
        raise ValueError(f"{name} must be between {minimum} and 2**32 - 1")


def _integers(values: npt.ArrayLike, name: str) -> npt.NDArray[np.generic]:
    array = np.asarray(values)
    if array.dtype.kind in ("i", "u") or not array.size:
        return array

    # NumPy can infer float64 for a list mixing small ints and large uint64 seeds.
    exact = np.asarray(values, dtype=object)
    for value in exact.flat:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must contain integers")

    return exact


def unsigned_array[T: (np.uint32, np.uint64)](
    values: npt.ArrayLike, dtype: type[T], name: str
) -> npt.NDArray[T]:
    array = _integers(values, name)
    if array.size and (int(array.min()) < 0 or int(array.max()) > np.iinfo(dtype).max):
        raise ValueError(f"{name} values must fit {np.dtype(dtype).name}")

    return np.ascontiguousarray(array, dtype=dtype)


def control_bounds(
    joints: Sequence[ControlJoint],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    lower = np.array([joint["lower"] for joint in joints], dtype=np.float64)
    upper = np.array([joint["upper"] for joint in joints], dtype=np.float64)

    with np.errstate(over="ignore"):
        lower32, upper32 = (array.astype(np.float32) for array in (lower, upper))
    span = upper32.astype(np.float64) - lower32.astype(np.float64)
    fits = (span > 0) & (span <= np.finfo(np.float32).max)
    if not (np.isfinite(lower32).all() and np.isfinite(upper32).all() and fits.all()):
        raise ValueError("control joint bounds must be finite and increasing in float32")
    return lower, upper, span
