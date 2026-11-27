"""Dosya/veri üretmeden çalıştır: python -B -m unittest discover -s tests -v."""

import unittest
import warnings
import ast
import json
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import time

import numpy as np

from src.metrics import all_metrics, corr, prd, rmse, snr_db, snr_improvement
from src.metrics import match_peaks, sensitivity, ppv, rpeak_metrics


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.c = np.array([1, -1, 1, -1], dtype=np.float32)
        self.n = np.array([2, 0, 2, 0], dtype=np.float32)
        self.y = np.array([1.5, -0.5, 1.5, -0.5], dtype=np.float32)

    def test_hand_calculated_metrics(self):
        # Hedef enerjisi 4, giriş hata enerjisi 4, çıkış hata enerjisi 1.
        expected = {
            "snr_in": 0.0, "snr_out": 6.020599913279624,
            "snr_imp": 6.020599913279624, "rmse": 0.5,
            "prd": 50.0, "corr": 1.0,
        }
        actual = all_metrics(self.c, self.n, self.y)
        self.assertEqual(set(actual), set(expected))
        for key, value in expected.items():
            with self.subTest(metric=key):
                self.assertIsInstance(actual[key], float)
                self.assertAlmostEqual(actual[key], value, places=12)

    def test_identity_has_zero_improvement(self):
        self.assertEqual(snr_improvement(self.c, self.n, self.n), 0.0)

    def test_worse_output_has_negative_improvement(self):
        self.assertAlmostEqual(
            snr_improvement(self.c, self.n, self.c + 2),
            -6.020599913279624,
        )

    def test_perfect_output(self):
        result = all_metrics(self.c, self.n, self.c)
        self.assertEqual(result["snr_out"], float("inf"))
        self.assertEqual(result["snr_imp"], float("inf"))
        self.assertEqual(result["rmse"], 0.0)
        self.assertEqual(result["prd"], 0.0)
        self.assertAlmostEqual(result["corr"], 1.0)

    def test_perfect_noisy_input_is_rejected(self):
        for y in (self.c, self.y):
            with self.subTest(output=y.tolist()):
                with self.assertRaises(ValueError):
                    snr_improvement(self.c, self.c, y)
                with self.assertRaises(ValueError):
                    all_metrics(self.c, self.c, y)

    def test_zero_energy_target(self):
        zero = np.zeros(4)
        for fn in (snr_db, prd):
            with self.subTest(metric=fn.__name__):
                with self.assertRaises(ValueError):
                    fn(zero, self.y)
        self.assertEqual(rmse(zero, zero), 0.0)

    def test_constant_correlation_is_nan_without_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for c, y in (([1], [2]), ([1, 1], [1, 2]), ([1, 2], [3, 3])):
                with self.subTest(c=c, y=y):
                    self.assertTrue(np.isnan(corr(c, y)))

    def test_pearson_sign_and_amplitude_invariance(self):
        self.assertAlmostEqual(corr(self.c, 3 * self.c + 7), 1.0)
        self.assertAlmostEqual(corr(self.c, -self.c), -1.0)

    def test_energy_denominator_is_not_centered(self):
        self.assertAlmostEqual(snr_db([2, 2], [1, 1]), 6.020599913279624)
        self.assertEqual(prd([2, 2], [1, 1]), 50.0)

    def test_cast_before_subtraction_avoids_integer_overflow(self):
        c = np.array([120, -120], dtype=np.int8)
        y = np.array([-120, 120], dtype=np.int8)
        self.assertEqual(rmse(c, y), 240.0)
        self.assertEqual(prd(c, y), 200.0)
        self.assertAlmostEqual(snr_db(c, y), -6.020599913279624)

    def test_invalid_inputs(self):
        bad_inputs = ([], [[1, 2]], [1, 2, 3], [np.nan] * 4,
                      [np.inf] * 4, [1j] * 4, ["invalid"] * 4)
        for bad in bad_inputs:
            for fn in (snr_db, rmse, prd, corr):
                with self.subTest(metric=fn.__name__, bad=repr(bad)):
                    with self.assertRaises(ValueError):
                        fn(self.c, bad)
                    with self.assertRaises(ValueError):
                        fn(bad, self.c)
            for position in range(3):
                args = [self.c, self.n, self.y]
                args[position] = bad
                for fn in (snr_improvement, all_metrics):
                    with self.subTest(metric=fn.__name__, position=position):
                        with self.assertRaises(ValueError):
                            fn(*args)

    def test_inputs_are_not_modified(self):
        arrays = (self.c, self.n, self.y)
        originals = [array.copy() for array in arrays]
        for array in arrays:
            array.flags.writeable = False
        all_metrics(*arrays)
        for array, original in zip(arrays, originals):
            np.testing.assert_array_equal(array, original)

    def test_extreme_finite_values_raise_without_overflow_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for fn in (snr_db, rmse, prd, corr):
                with self.subTest(metric=fn.__name__):
                    with self.assertRaises(ValueError):
                        fn([1e200, -1e200], [0, 0])


class RPeakMetricsTests(unittest.TestCase):
    def test_same_half_open_interval_applies_to_both_lists(self):
        result = rpeak_metrics(
            [0, 17, 18, 100, 3581, 3582, 3599],
            [1, 16, 18, 100, 3581, 3583, 3598],
            segment_len=3600, edge_margin=18,
        )
        self.assertEqual(result, {
            "tp": 3, "fp": 0, "fn": 0, "sensitivity": 1.0, "ppv": 1.0,
        })

    def test_extra_interior_detection_counts_without_annotations(self):
        self.assertEqual(match_peaks(
            [0], [0, 100], segment_len=3600, edge_margin=18,
        ), (0, 1, 0))

    def test_segment_validation_precedes_cropping(self):
        for true, det in (([3600], []), ([], [3600])):
            with self.assertRaises(ValueError):
                match_peaks(true, det, segment_len=3600, edge_margin=18)
        for kwargs in ({"edge_margin": 18}, {"segment_len": 0},
                       {"segment_len": 36, "edge_margin": 18},
                       {"segment_len": True}, {"segment_len": 3600, "edge_margin": -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    match_peaks([], [], **kwargs)

    def test_hand_calculated_counts_and_rates(self):
        # İki doğru tespit, bir fazla tespit, iki kaçırılmış anotasyon.
        result = rpeak_metrics([100, 300, 500, 700], [105, 290, 900])
        self.assertEqual(result, {
            "tp": 2, "fp": 1, "fn": 2,
            "sensitivity": 0.5, "ppv": 2 / 3,
        })

    def test_tolerance_is_inclusive_on_both_sides(self):
        for offset, expected in ((-19, (0, 1, 1)), (-18, (1, 0, 0)),
                                 (18, (1, 0, 0)), (19, (0, 1, 1))):
            with self.subTest(offset=offset):
                self.assertEqual(match_peaks([100], [100 + offset]), expected)

    def test_one_annotation_cannot_match_two_detections(self):
        self.assertEqual(match_peaks([100], [99, 101]), (1, 1, 0))

    def test_one_detection_cannot_match_two_annotations(self):
        self.assertEqual(match_peaks([100, 120], [110]), (1, 0, 1))

    def test_matching_maximizes_true_positives(self):
        # En yakın tespiti önce seçmek iki yerine tek eşleşme üretebilir.
        self.assertEqual(match_peaks([100, 120], [82, 105]), (2, 0, 0))

    def test_unsorted_indices_and_inputs_are_preserved(self):
        true = np.array([300, 0, 100])
        det = np.array([118, 300, 0])
        original_true, original_det = true.copy(), det.copy()
        true.flags.writeable = det.flags.writeable = False
        self.assertEqual(match_peaks(true, det), (3, 0, 0))
        np.testing.assert_array_equal(true, original_true)
        np.testing.assert_array_equal(det, original_det)

    def test_custom_and_zero_tolerance(self):
        self.assertEqual(match_peaks([100], [101], tol=0), (0, 1, 1))
        self.assertEqual(match_peaks([100], [100], tol=0), (1, 0, 0))
        self.assertEqual(match_peaks([100], [125], tol=25), (1, 0, 0))

    def test_empty_peak_lists_and_undefined_rates(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            empty = rpeak_metrics([], [])
            self.assertEqual((empty["tp"], empty["fp"], empty["fn"]), (0, 0, 0))
            self.assertTrue(np.isnan(empty["sensitivity"]))
            self.assertTrue(np.isnan(empty["ppv"]))
            missed = rpeak_metrics([100], [])
            self.assertEqual(missed["sensitivity"], 0.0)
            self.assertTrue(np.isnan(missed["ppv"]))
            extra = rpeak_metrics([], [100])
            self.assertTrue(np.isnan(extra["sensitivity"]))
            self.assertEqual(extra["ppv"], 0.0)

    def test_invalid_peak_indices(self):
        for bad in ([-1], [1.5], [np.nan], [np.inf], [True],
                    [1, 1], [[100]], ["100"], [1j]):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    match_peaks(bad, [100])
                with self.assertRaises(ValueError):
                    match_peaks([100], bad)

    def test_invalid_tolerance(self):
        for bad in (-1, 1.5, np.nan, np.inf, True, "18"):
            with self.subTest(tol=bad):
                with self.assertRaises(ValueError):
                    match_peaks([100], [100], tol=bad)

    def test_count_functions(self):
        self.assertEqual(sensitivity(9, 1), 0.9)
        self.assertEqual(ppv(9, 3), 0.75)
        for fn in (sensitivity, ppv):
            for bad in (-1, 0.5, np.nan, np.inf, True, "1"):
                with self.subTest(metric=fn.__name__, count=bad):
                    with self.assertRaises(ValueError):
                        fn(bad, 1)
                    with self.assertRaises(ValueError):
                        fn(1, bad)


class NotebookIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "02_modelleme.ipynb"
        cls.notebook = json.loads(path.read_text(encoding="utf-8"))

    def tagged_code(self, tag, notebook=None):
        """Hücre sırasından bağımsız, benzersiz kod etiketi ile seç."""
        notebook = self.notebook if notebook is None else notebook
        cells = [cell for cell in notebook["cells"]
                 if tag in cell.get("metadata", {}).get("tags", [])]
        self.assertEqual(len(cells), 1, f"Eksik veya yinelenen hücre etiketi: {tag}")
        self.assertEqual(cells[0]["cell_type"], "code")
        return "".join(cells[0]["source"])

    def test_tag_selection_survives_inserted_markdown_and_reordering(self):
        changed = {"cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["Açıklama"]},
            *reversed(self.notebook["cells"]),
        ]}
        for tag in ("project-data-load", "identity-check", "baseline-example",
                    "baseline-single-segment", "metric-summary", "rpeak-evaluation",
                    "benchmark-run", "comparison-figures"):
            with self.subTest(tag=tag):
                self.assertEqual(self.tagged_code(tag), self.tagged_code(tag, changed))

    def test_notebook_uses_shared_functions_and_valid_python(self):
        forbidden = {"snr_db", "rmse", "prd", "corr", "all_metrics", "match_peaks",
                     "denoise_nk", "denoise_bandpass", "denoise_wavelet", "denoise_nlms"}
        imports = set()
        for cell in self.notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell["source"]))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    self.assertNotIn(node.name, forbidden)
                if isinstance(node, ast.ImportFrom) and node.module in ("src.metrics", "src.baselines"):
                    imports.update(alias.name for alias in node.names)
        self.assertTrue(forbidden <= imports)

    def test_summary_preserves_visibility_of_nonfinite_values(self):
        import pandas as pd
        rows = []
        for value in (1.0, np.nan, np.inf, -np.inf):
            rows.append({"method": "example", "noise_type": "ma", "snr_db": 6,
                         **{k: value for k in ("snr_in", "snr_out", "snr_imp", "prd", "rmse", "corr", "time_ms")}})
        ns = {"np": np, "pd": pd, "res": pd.DataFrame(rows), "RES_DIR": "unused",
              "display": lambda value: None}
        code = self.tagged_code("metric-summary")
        with patch.object(pd.DataFrame, "to_csv"), patch("builtins.print"):
            exec(code, ns)
        audit = ns["metric_audit"].iloc[0]
        self.assertEqual(tuple(audit[k] for k in (
            "total_count", "finite_count", "nan_count", "posinf_count", "neginf_count",
        )), (4, 1, 1, 1, 1))
        self.assertTrue(np.isnan(ns["tab1"].loc["example", "ortalama"]))

    def test_rpeak_notebook_uses_same_interval_and_count_aggregation(self):
        import pandas as pd
        ns = {"np": np, "pd": pd, "time": time, "FS": 360, "SEG_LEN": 3600,
              "RES_DIR": "unused", "outputs": {}, "noisy": np.zeros((1, 3600)),
              "test": pd.DataFrame([{"pair_id": 0, "clean_idx": 0, "record": 119,
                                     "noise_type": "ma", "snr_db": -6}]),
              "rpeaks": [[0, 100, 3599]], "rpeak_metrics": rpeak_metrics,
              "sensitivity": sensitivity, "ppv": ppv, "display": lambda value: None,
              "nk": SimpleNamespace(ecg_peaks=lambda *args, **kwargs:
                                    (None, {"ECG_R_Peaks": [0, 100, 3599]}))}
        code = self.tagged_code("rpeak-evaluation")
        with patch.object(pd.DataFrame, "to_csv"), patch("builtins.print"):
            exec(code, ns)
        self.assertEqual(ns["TOL"], 18)
        self.assertEqual(ns["EDGE_MARGIN"], 0)
        self.assertEqual(tuple(ns["pk"].iloc[0][k] for k in ("tp", "fp", "fn")), (3, 0, 0))
        counts = pd.DataFrame([
            {"method": "example", "tp": 1, "fp": 0, "fn": 0},
            {"method": "example", "tp": 1, "fp": 2, "fn": 3},
        ])
        agg = ns["aggregate_peaks"](counts, ["method"])
        self.assertEqual(agg.loc["example", "sensitivity"], 2 / 5)
        self.assertEqual(agg.loc["example", "ppv"], 2 / 4)


if __name__ == "__main__":
    unittest.main()
