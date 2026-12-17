"""Manual MAT importer checks: python -m unittest discover -s tests -v."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import savemat


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reference_io", ROOT / "src" / "reference_io.py")
reference_io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference_io)


class ReferenceIOTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "reference.mat"

    def write(self, variables):
        savemat(self.path, variables, do_compression=True)
        return self.path

    def test_john_preallocated_layout_trims_padding_preserves_ids_and_interior_origin(self):
        raw = np.zeros((5, 8, 2))
        raw[0, :4] = [[11, 12], [0, 0], [15, 18], [20, 21]]
        raw[3, :2] = [[30, 40], [31, 42]]
        traces, metadata = reference_io.load_trace_file(self.write({"sample_rawTrace": raw}))
        self.assertEqual(metadata["trace_ids"], [1, 4])
        self.assertEqual(metadata["empty_trace_ids"], [2, 3, 5])
        self.assertEqual(metadata["point_counts"], [4, 2])
        self.assertEqual(metadata["trailing_zero_points_removed"], {"1": 4, "4": 6})
        np.testing.assert_array_equal(traces[0], raw[0, :4])
        np.testing.assert_array_equal(traces[1], raw[3, :2])
        self.assertEqual(metadata["source_shape"], [5, 8, 2])
        self.assertEqual(metadata["coordinate_transform"], "none")

    def test_nx2_single_trace_preserves_origin_endpoints_even_when_john_named(self):
        points = np.array([[4.5, 7.25], [8, 9], [0, 0]])
        traces, metadata = reference_io.load_trace_file(self.write({"sample_smoothTrace": points}))
        self.assertEqual(metadata["trace_ids"], [1])
        self.assertEqual(metadata["padding_policy"], "none")
        np.testing.assert_array_equal(traces[0], points)

    def test_generic_3d_does_not_infer_padding_or_delete_origin(self):
        raw = np.zeros((3, 4, 2))
        raw[1, :2] = [[2, 3], [5, 6]]
        traces, metadata = reference_io.load_trace_file(self.write({"traces": raw}))
        self.assertEqual(metadata["trace_ids"], [1, 2, 3])
        self.assertEqual(metadata["padding_policy"], "none")
        for actual, expected in zip(traces, raw):
            np.testing.assert_array_equal(actual, expected)

    def test_john_named_without_unused_slots_keeps_terminal_zero(self):
        raw = np.array([[[4, 5], [7, 8], [0, 0]]], dtype=float)
        traces, metadata = reference_io.load_trace_file(self.write({"sample_smoothData": raw}))
        self.assertEqual(metadata["padding_policy"], "none")
        np.testing.assert_array_equal(traces[0], raw[0])

    def test_all_zero_john_preallocation_contains_no_annotated_traces(self):
        raw = np.zeros((1000, 100, 2))
        traces, metadata = reference_io.load_trace_file(self.write({"sample_rawTrace": raw}))
        self.assertEqual(traces, [])
        self.assertEqual(metadata["trace_ids"], [])
        self.assertEqual(metadata["trace_count"], 0)
        self.assertEqual(metadata["source_trace_slots"], 1000)
        self.assertEqual(metadata["empty_trace_ids"], list(range(1, 1001)))
        self.assertEqual(metadata["padding_policy"], "john_named_preallocated_array_trailing_exact_zero_xy")

    def test_cells_with_varying_lengths_and_empty_slots_keep_matlab_linear_ids(self):
        cells = np.empty((2, 2), dtype=object)
        cells[0, 0] = np.array([[1, 2], [3, 4]])
        cells[1, 0] = np.empty((0, 0))
        cells[0, 1] = np.array([[0, 0], [5, 6], [0, 0]])
        cells[1, 1] = np.array([[9, 10]])
        traces, metadata = reference_io.load_trace_file(self.write({"fiber_cells": cells}))
        self.assertEqual(metadata["trace_ids"], [1, 3, 4])
        self.assertEqual(metadata["empty_trace_ids"], [2])
        for trace, cell in zip(traces, [cells[0, 0], cells[0, 1], cells[1, 1]]):
            np.testing.assert_array_equal(trace, cell)

    def test_singleton_cell_retains_trace_shape(self):
        cells = np.empty((1, 1), dtype=object)
        cells[0, 0] = np.array([[2, 3], [5, 7]])
        traces, metadata = reference_io.load_trace_file(self.write({"one": cells}))
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0].shape, (2, 2))
        self.assertEqual(metadata["trace_ids"], [1])

    def test_invalid_nonempty_cell_is_not_silently_skipped(self):
        cells = np.empty((1, 3), dtype=object)
        cells[0, 0] = np.array([[1, 2], [3, 4]])
        cells[0, 1] = np.empty((0, 0))
        cells[0, 2] = np.array([[1, 2, 3], [4, 5, 6]])
        with self.assertRaisesRegex(reference_io.ReferenceFormatError, "cell 3.*expected Nx2"):
            reference_io.load_trace_file(self.write({"traces": cells}))

    def test_nonfinite_coordinate_rejected_before_padding_interpretation(self):
        points = np.array([[1, 2], [np.nan, 4]])
        with self.assertRaisesRegex(reference_io.ReferenceFormatError, "nonfinite"):
            reference_io.load_trace_file(self.write({"points": points}))
        points[1, 0] = np.inf
        with self.assertRaisesRegex(reference_io.ReferenceFormatError, "nonfinite"):
            reference_io.load_trace_file(self.write({"points": points}))

    def test_ambiguous_variables_require_explicit_selection(self):
        first = np.array([[1, 2], [3, 4]])
        second = np.array([[11, 12], [13, 14]])
        path = self.write({"first": first, "second": second, "notes": "metadata"})
        with self.assertRaisesRegex(reference_io.ReferenceFormatError, "Ambiguous trace variables"):
            reference_io.load_trace_file(path)
        traces, metadata = reference_io.load_trace_file(path, variable="second")
        np.testing.assert_array_equal(traces[0], second)
        self.assertEqual(metadata["variable"], "second")
        self.assertIn("first", metadata["available_variables"])

    def test_unsupported_transposed_and_4d_arrays_not_guessed(self):
        for bad in [np.ones((2, 5)), np.ones((2, 3, 2, 2)), np.ones((3, 2, 5))]:
            with self.subTest(shape=bad.shape):
                path = self.write({"points": bad})
                with self.assertRaisesRegex(reference_io.ReferenceFormatError, "unsupported trace shape"):
                    reference_io.load_trace_file(path, "points")

    def test_vector_full_padding_and_singleton_are_preserved(self):
        values = np.array([[0.9], [0], [0.7], [0], [0]])
        actual, metadata = reference_io.load_numeric_vector(self.write({"straightness": values}))
        np.testing.assert_array_equal(actual, values[:, 0])
        self.assertEqual(metadata["vector_length"], 5)
        self.assertEqual(metadata["zero_count"], 3)
        self.assertEqual(metadata["source_shape"], [5, 1])
        scalar, metadata = reference_io.load_numeric_vector(self.write({"value": np.array([[0.75]])}))
        np.testing.assert_array_equal(scalar, [0.75])
        self.assertEqual(metadata["source_shape"], [1, 1])

    def test_ambiguous_vector_requires_selection_and_matrix_is_not_flattened(self):
        path = self.write({"a": np.array([[0.7, 0.8]]), "b": np.array([[0.9]])})
        with self.assertRaisesRegex(reference_io.ReferenceFormatError, "Ambiguous numeric vector"):
            reference_io.load_numeric_vector(path)
        actual, _ = reference_io.load_numeric_vector(path, "b")
        np.testing.assert_array_equal(actual, [0.9])
        path = self.write({"matrix": np.ones((3, 4))})
        with self.assertRaisesRegex(reference_io.ReferenceFormatError, "unsupported numeric vector shape"):
            reference_io.load_numeric_vector(path, "matrix")

    def test_complex_coordinates_and_nonfinite_values_are_rejected(self):
        path = self.write({"points": np.ones((4, 2), dtype=complex)})
        with self.assertRaisesRegex(reference_io.ReferenceFormatError, "No supported trace"):
            reference_io.load_trace_file(path)
        path = self.write({"values": np.array([[0.9, np.nan]])})
        with self.assertRaisesRegex(reference_io.ReferenceFormatError, "nonfinite"):
            reference_io.load_numeric_vector(path)

    def test_missing_variable_error_names_available_variables(self):
        path = self.write({"points": np.array([[1, 2], [3, 4]])})
        with self.assertRaisesRegex(reference_io.ReferenceFormatError, "Available variables: points"):
            reference_io.load_trace_file(path, "missing")

    def test_v73_header_has_actionable_conversion_error(self):
        self.path.write_bytes(b"MATLAB 7.3 MAT-file" + b" " * 200)
        with self.assertRaisesRegex(reference_io.ReferenceFormatError, "v7.3/HDF5.*-v7"):
            reference_io.load_trace_file(self.path)


if __name__ == "__main__":
    unittest.main()
