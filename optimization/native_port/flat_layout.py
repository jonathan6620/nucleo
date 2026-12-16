"""Independent CPU oracle for Nucleo flat atoms and native dense/window gathers.

This creates derived indices only. It never changes original features, reference
availability, token categories, model outputs or RNG state.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int32]
FloatArray = NDArray[np.float32]


def readonly(value: NDArray[Any]) -> NDArray[Any]:
    value.setflags(write=False)
    return value


@dataclass(frozen=True)
class AtomLayout:
    tokens: int
    atoms: int
    windows: int
    flat_to_dense: IntArray
    dense_to_flat: IntArray
    q_to_dense: IntArray
    k_to_query: IntArray
    q_to_token: IntArray
    k_to_token: IntArray
    q_presence: FloatArray
    k_presence: FloatArray
    dense_presence: FloatArray

    def inventory(self) -> dict[str, Any]:
        """Hash each derived array separately, with its shape and dtype."""
        result: dict[str, Any] = {
            "schema": "nucleo_flat_layout_v1",
            "tokens": self.tokens,
            "atoms": self.atoms,
            "windows": self.windows,
            "dense_slots": 24,
            "query_width": 32,
            "key_width": 128,
            "key_left_offset": 48,
        }
        result["arrays"] = {
            f.name: {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            }
            for f in fields(self)
            if isinstance(array := getattr(self, f.name), np.ndarray)
        }
        return result


def make_layout(
    atom_to_token: NDArray[Any], atom_to_slot: NDArray[Any], *, tokens: int
) -> AtomLayout:
    """Prove injective dense24 mapping and original contiguous 32/128 windows.

    Invalid gather indices are zero, with independent FP32 presence arrays.
    Reference availability is deliberately not an input: every flat atom exists.
    Empty tokens remain represented in the declared token axis.
    """
    if type(tokens) is not int or not 0 < tokens <= np.iinfo(np.int32).max // 24:
        raise ValueError("Token count must fit positive dense24 int32 indexing")
    token = np.asarray(atom_to_token)
    slot = np.asarray(atom_to_slot)
    if (
        token.ndim != 1
        or slot.shape != token.shape
        or token.dtype.kind not in "iu"
        or slot.dtype.kind not in "iu"
        or not 0 < token.size <= 24 * tokens
    ):
        raise ValueError("Require nonempty, equally sized integer atom-index vectors")
    if np.any(token < 0) or np.any(token >= tokens) or np.any(slot < 0) or np.any(slot >= 24):
        raise ValueError("Atom token/slot index outside declared dense24 layout")
    token = token.astype(np.int64, copy=True)
    slot = slot.astype(np.int64, copy=True)
    dense = token * 24 + slot
    if np.unique(dense).size != dense.size:
        raise ValueError("Two flat atoms map to the same dense slot")
    atoms = int(token.size)
    windows = (atoms + 31) // 32
    flat_to_dense = dense.astype(np.int32)
    dense_to_flat = np.zeros(tokens * 24, dtype=np.int32)
    dense_presence = np.zeros(tokens * 24, dtype=np.float32)
    dense_to_flat[flat_to_dense] = np.arange(atoms, dtype=np.int32)
    dense_presence[flat_to_dense] = 1
    q_flat = np.arange(windows * 32, dtype=np.int64)
    k_flat = (
        np.arange(windows, dtype=np.int64)[:, None] * 32
        + np.arange(128, dtype=np.int64)[None, :]
        - 48
    ).reshape(-1)
    q_valid = q_flat < atoms
    k_valid = (k_flat >= 0) & (k_flat < atoms)
    q_to_dense = np.zeros(q_flat.shape, dtype=np.int32)
    q_to_token = np.zeros(q_flat.shape, dtype=np.int32)
    k_to_query = np.zeros(k_flat.shape, dtype=np.int32)
    k_to_token = np.zeros(k_flat.shape, dtype=np.int32)
    q_to_dense[q_valid] = flat_to_dense[q_flat[q_valid]]
    q_to_token[q_valid] = token[q_flat[q_valid]]
    k_to_query[k_valid] = k_flat[k_valid]
    k_to_token[k_valid] = token[k_flat[k_valid]]
    arrays = (
        flat_to_dense,
        dense_to_flat,
        q_to_dense,
        k_to_query,
        q_to_token,
        k_to_token,
        q_valid.astype(np.float32),
        k_valid.astype(np.float32),
        dense_presence,
    )
    if not np.array_equal(dense_to_flat[flat_to_dense], np.arange(atoms)):
        raise RuntimeError("Dense inverse does not recover every original flat atom")
    for array in arrays:
        readonly(array)
    return AtomLayout(tokens, atoms, windows, *arrays)


def flat_to_dense_values(values: NDArray[Any], layout: AtomLayout) -> NDArray[Any]:
    """Scatter actual flat values into dense slots; holes are exactly zero."""
    array = np.asarray(values)
    if array.ndim < 1 or array.shape[0] != layout.atoms:
        raise ValueError("Wrong flat atom axis")
    result = np.zeros((layout.tokens * 24, *array.shape[1:]), dtype=array.dtype)
    result[layout.flat_to_dense] = array
    return result


def dense_to_flat_values(values: NDArray[Any], layout: AtomLayout) -> NDArray[Any]:
    """Gather every original atom in its original order, including ref-mask zeros."""
    array = np.asarray(values)
    if array.ndim < 1 or array.shape[0] != layout.tokens * 24:
        raise ValueError("Wrong dense atom axis")
    return array[layout.flat_to_dense].copy()


def atom_windows(values: NDArray[Any], layout: AtomLayout) -> tuple[NDArray[Any], NDArray[Any]]:
    """Construct original flat query/key windows with physical padding only."""
    array = np.asarray(values)
    if array.ndim < 1 or array.shape[0] != layout.atoms:
        raise ValueError("Wrong flat atom axis")
    queries = np.zeros((layout.windows * 32, *array.shape[1:]), dtype=array.dtype)
    queries[: layout.atoms] = array
    keys = queries[layout.k_to_query].copy()
    keys[layout.k_presence == 0] = 0
    return (
        queries.reshape(layout.windows, 32, *array.shape[1:]),
        keys.reshape(layout.windows, 128, *array.shape[1:]),
    )
