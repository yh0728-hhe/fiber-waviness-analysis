"""Read manual-reference MAT files without changing their coordinate system.

Supported trace layouts are one numeric ``[point, xy]`` matrix, a numeric
``[trace, point, xy]`` array, and MATLAB cells containing ``[point, xy]``
matrices. Cells use MATLAB column-major linear IDs, including empty cells.
No transpose, coordinate-origin adjustment, or smoothing is inferred here.

John's named ``*_rawTrace``, ``*_smoothTrace`` and ``*_smoothData`` 3D arrays
use preallocated zero slots. When such an array has unused all-zero trace
slots, terminal [0, 0] point rows are interpreted as padding. Interior zero
points are retained. This rule never applies to ordinary Nx2/cell traces or
unnamed 3D arrays. The metadata records the rule and the original trace IDs.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.io import loadmat


class ReferenceFormatError(ValueError):
    """A manual-reference file needs an explicit selection or conversion."""


_JOHN_TRACE_NAME = re.compile(r"(?:^|_)(?:rawTrace|smoothTrace|smoothData)$", re.IGNORECASE)
_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def _description(value: Any) -> dict:
    array = np.asarray(value)
    return {"shape": list(array.shape), "dtype": str(array.dtype)}


def _read_mat(path: str | Path) -> tuple[dict, dict]:
    source = Path(path).expanduser().resolve()
    with source.open("rb") as handle:
        header = handle.read(1024)
    if (b"MATLAB 7.3 MAT-file" in header or
            header.startswith(_HDF5_SIGNATURE) or header[512:520] == _HDF5_SIGNATURE):
        raise ReferenceFormatError(
            "MATLAB v7.3/HDF5 files are not supported by this importer. "
            "Re-save the required variable in MATLAB using "
            "save('converted.mat', 'variable_name', '-v7'), then retry."
        )
    try:
        data = loadmat(source, squeeze_me=False, struct_as_record=True,
                       chars_as_strings=False, verify_compressed_data_integrity=True)
    except NotImplementedError as exc:
        raise ReferenceFormatError(
            "This MAT format is unsupported (possibly MATLAB v7.3/HDF5). "
            "Re-save the required variable with MATLAB save(..., '-v7')."
        ) from exc
    except (ValueError, TypeError, OSError) as exc:
        raise ReferenceFormatError(f"Cannot read MAT file {source.name}: {exc}") from exc
    variables = {name: value for name, value in data.items() if not name.startswith("__")}
    mat_header = data.get("__header__", b"")
    if isinstance(mat_header, bytes):
        mat_header = mat_header.decode("utf-8", errors="replace").strip()
    metadata = {
        "source_file": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "mat_header": str(mat_header),
        "mat_version": str(data.get("__version__", "unknown")),
        "available_variables": {name: _description(value) for name, value in variables.items()},
    }
    return variables, metadata


def _is_real_numeric(value: Any) -> bool:
    return isinstance(value, np.ndarray) and value.dtype.kind in "iuf"


def _trace_layout(value: Any) -> str | None:
    if not isinstance(value, np.ndarray):
        return None
    if value.dtype == object:
        return "cell_of_point_xy"
    if not _is_real_numeric(value):
        return None
    if value.ndim == 2 and value.shape[1] == 2:
        return "point_xy"
    if value.ndim == 3 and value.shape[2] == 2:
        return "trace_point_xy"
    return None


def _is_vector(value: Any) -> bool:
    return (_is_real_numeric(value) and
            (value.ndim <= 1 or (value.ndim == 2 and 1 in value.shape)))


def _select_variable(variables: dict, variable: str | None, *, kind: str) -> tuple[str, np.ndarray]:
    accepts = _trace_layout if kind == "trace" else _is_vector
    if variable is not None:
        if not isinstance(variable, str) or not variable:
            raise ReferenceFormatError("variable must be a nonempty MATLAB variable name.")
        if variable not in variables:
            raise ReferenceFormatError(
                f"Variable {variable!r} not found. Available variables: {', '.join(variables) or '(none)'}."
            )
        if not accepts(variables[variable]):
            info = _description(variables[variable])
            expected = "Nx2, [trace, point, 2], or cells of Nx2" if kind == "trace" else "a scalar, row vector, or column vector"
            raise ReferenceFormatError(
                f"Variable {variable!r} has unsupported {kind} shape/type {info}; expected {expected}. "
                "Transpose or convert the source explicitly; no layout is guessed."
            )
        return variable, variables[variable]
    candidates = [name for name, value in variables.items() if accepts(value)]
    if len(candidates) > 1:
        raise ReferenceFormatError(
            f"Ambiguous {kind} variables: {', '.join(candidates)}. "
            "Select one with variable='exact_matlab_name'."
        )
    if not candidates:
        descriptions = {name: _description(value) for name, value in variables.items()}
        raise ReferenceFormatError(
            f"No supported {kind} variable found. Available variables: {descriptions}. "
            "Expected Nx2 / [trace, point, 2] / cells of Nx2 for traces, or a real numeric vector for values."
        )
    name = candidates[0]
    return name, variables[name]


def _finite_float(value: np.ndarray, context: str) -> np.ndarray:
    if not _is_real_numeric(value):
        raise ReferenceFormatError(f"{context}: expected real numeric data, found {value.dtype}.")
    if value.dtype.kind in "iu" and value.size:
        if np.any(value > 2**53) or (value.dtype.kind == "i" and np.any(value < -(2**53))):
            raise ReferenceFormatError(f"{context}: integer values exceed exact float64 coordinate precision.")
    result = np.array(value, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ReferenceFormatError(f"{context}: nonfinite values (NaN or infinity) are not supported.")
    return result


def load_trace_file(path: str | Path, variable: str | None = None) -> tuple[list[np.ndarray], dict]:
    """Return ordered Nx2 float traces and metadata with original one-based IDs.

    ``metadata['trace_ids'][i]`` is the MATLAB trace/cell ID of ``traces[i]``.
    Empty cells and recognized preallocated trace slots are omitted without
    renumbering the remaining traces. Every nonempty cell must be valid.
    Single-point traces are preserved for downstream validity decisions.
    """
    variables, metadata = _read_mat(path)
    name, value = _select_variable(variables, variable, kind="trace")
    layout = _trace_layout(value)
    metadata.update(variable=name, source_shape=list(value.shape), source_dtype=str(value.dtype),
                    layout=layout, coordinate_transform="none", point_order="preserved",
                    trace_ids=[], empty_trace_ids=[], trailing_zero_points_removed={},
                    padding_policy="none")
    traces: list[np.ndarray] = []

    if layout == "point_xy":
        trace = _finite_float(value, f"Variable {name!r}")
        if len(trace):
            traces.append(trace)
            metadata["trace_ids"].append(1)
        else:
            metadata["empty_trace_ids"].append(1)
        metadata["source_trace_slots"] = 1
    elif layout == "trace_point_xy":
        array = _finite_float(value, f"Variable {name!r}")
        empty_slots = np.all(array == 0, axis=(1, 2))
        john_padding = bool(_JOHN_TRACE_NAME.search(name) and empty_slots.any())
        metadata["source_trace_slots"] = len(array)
        if john_padding:
            metadata["padding_policy"] = "john_named_preallocated_array_trailing_exact_zero_xy"
        for offset, trace in enumerate(array):
            trace_id = offset + 1
            if john_padding and empty_slots[offset]:
                metadata["empty_trace_ids"].append(trace_id)
                continue
            if john_padding:
                stop = int(np.flatnonzero(np.any(trace != 0, axis=1))[-1]) + 1
                removed = len(trace) - stop
                if removed:
                    metadata["trailing_zero_points_removed"][str(trace_id)] = removed
                trace = trace[:stop].copy()
            if not len(trace):
                metadata["empty_trace_ids"].append(trace_id)
                continue
            traces.append(trace)
            metadata["trace_ids"].append(trace_id)
    else:
        metadata["source_trace_slots"] = value.size
        metadata["cell_linear_order"] = "MATLAB column-major (Fortran order)"
        for offset, cell in enumerate(value.ravel(order="F")):
            trace_id = offset + 1
            if not isinstance(cell, np.ndarray):
                raise ReferenceFormatError(f"Variable {name!r}, cell {trace_id}: expected a numeric Nx2 matrix.")
            if cell.size == 0:
                metadata["empty_trace_ids"].append(trace_id)
                continue
            if cell.ndim != 2 or cell.shape[1] != 2:
                raise ReferenceFormatError(
                    f"Variable {name!r}, cell {trace_id}: expected Nx2, found {cell.shape}; "
                    "transpose or convert explicitly."
                )
            trace = _finite_float(cell, f"Variable {name!r}, cell {trace_id}")
            traces.append(trace)
            metadata["trace_ids"].append(trace_id)
    metadata["trace_count"] = len(traces)
    metadata["point_counts"] = [len(trace) for trace in traces]
    return traces, metadata


def load_numeric_vector(path: str | Path, variable: str | None = None) -> tuple[np.ndarray, dict]:
    """Return a real finite scalar/vector, preserving zeros and MATLAB order.

    The full vector is retained: callers must align values to trace_ids rather
    than dropping zeros and silently shifting the association with traces.
    """
    variables, metadata = _read_mat(path)
    name, value = _select_variable(variables, variable, kind="numeric vector")
    vector = _finite_float(value, f"Variable {name!r}").ravel(order="F")
    metadata.update(variable=name, source_shape=list(value.shape), source_dtype=str(value.dtype),
                    layout="numeric_vector", storage_order="MATLAB column-major (Fortran order)",
                    vector_length=len(vector), zero_count=int(np.count_nonzero(vector == 0)),
                    padding_policy="none; full scalar vector preserved")
    return vector, metadata
