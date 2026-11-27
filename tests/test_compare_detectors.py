"""Aynı ham çiftler, aynı eşleştirme ve sayım üzerinden oran hesaplama."""

import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.compare_detectors import DETECTORS, aggregate_counts, evaluate_detectors, validate_pairs


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.noisy = np.zeros((4, 3600), dtype=np.float32)
        self.noisy[2] = 2
        self.noisy[3] = 3
        self.test = pd.DataFrame([
            {"pair_id": 3, "clean_idx": 1, "record": "119", "seg_idx": 1,
             "split": "test", "noise_type": "em", "snr_db": -6},
            {"pair_id": 2, "clean_idx": 0, "record": "119", "seg_idx": 0,
             "split": "test", "noise_type": "em", "snr_db": 6},
        ])

    def test_every_detector_gets_same_raw_pairs_and_explicit_protocol(self):
        calls = []

        def detector(x, **kwargs):
            calls.append((x[0], kwargs))
            x[:] = -1  # Kopyanın değiştirilmesi dataset'i etkilememeli.
            return None, {"ECG_R_Peaks": np.array([0, 118, 319, 3599])}

        original = self.noisy.copy()
        with patch("src.compare_detectors.nk.ecg_peaks", side_effect=detector), \
                contextlib.redirect_stdout(io.StringIO()):
            result = evaluate_detectors(self.test, self.noisy, [[100, 300], [0, 100, 3599]], 360)
        self.assertEqual(len(result), 6)
        self.assertEqual([float(x) for x, _ in calls], [3, 2, 3, 2, 3, 2])
        for i, name in enumerate(DETECTORS):
            group = result[result.detector == name]
            self.assertEqual(group.pair_id.tolist(), [3, 2])
            self.assertEqual(group.tp.tolist(), [3, 1])
            self.assertEqual(group.fp.tolist(), [1, 3])
            self.assertEqual(group.fn.tolist(), [0, 1])
            self.assertEqual(calls[2 * i][1], {"sampling_rate": 360, "method": name,
                                            "correct_artifacts": False, "show": False})
        np.testing.assert_array_equal(self.noisy, original)

    def test_aggregation_uses_counts_not_mean_of_segment_rates(self):
        frame = pd.DataFrame([
            {"detector": "neurokit", "pair_id": 1, "tp": 1, "fp": 0, "fn": 0, "time_ms": 2, "warning_count": 0},
            {"detector": "neurokit", "pair_id": 2, "tp": 1, "fp": 2, "fn": 3, "time_ms": 4, "warning_count": 1},
        ])
        result = aggregate_counts(frame, ["detector"]).iloc[0]
        self.assertEqual(result.sensitivity, 2 / 5)
        self.assertEqual(result.ppv, 2 / 4)
        self.assertEqual(result.warning_count, 1)

    def test_empty_detections_are_scored_and_errors_are_not_hidden(self):
        with patch("src.compare_detectors.nk.ecg_peaks", return_value=(None, {"ECG_R_Peaks": []})), \
                contextlib.redirect_stdout(io.StringIO()):
            result = evaluate_detectors(self.test, self.noisy, [[100, 300], [100]], 360,
                                        detectors=["neurokit"])
        self.assertTrue(result.sensitivity.eq(0).all())
        self.assertTrue(result.ppv.isna().all())
        with patch("src.compare_detectors.nk.ecg_peaks", side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(RuntimeError, "detector=neurokit, pair_id=3"):
                evaluate_detectors(self.test, self.noisy, [[100], [100]], 360)

    def test_notebook_uses_shared_function(self):
        p = Path(__file__).resolve().parents[1] / "notebooks" / "02_modelleme.ipynb"
        nb = json.loads(p.read_text(encoding="utf-8"))
        code = next("".join(c["source"]) for c in nb["cells"]
                    if "detector-comparison" in c.get("metadata", {}).get("tags", []))
        self.assertEqual(sum("detector-comparison" in c.get("metadata", {}).get("tags", [])
                             for c in nb["cells"]), 1)
        sample = pd.DataFrame({"run_id": ["unit-run"]})
        ns = {"DATA_DIR": Path("data"), "RES_DIR": Path("results")}
        with patch("src.compare_detectors.run_detector_comparison", return_value=(sample,) * 4) as run, \
                patch("IPython.display.Image"), patch("IPython.display.display"), \
                contextlib.redirect_stdout(io.StringIO()):
            exec(code, ns)
        run.assert_called_once_with(data_dir=Path("data"), out_dir=Path("results"), edge_margin=0, origin="notebook")

    def test_run_identity_and_complete_pair_coverage_are_required(self):
        with patch("src.compare_detectors.nk.ecg_peaks",
                   return_value=(None, {"ECG_R_Peaks": [100]})), \
                contextlib.redirect_stdout(io.StringIO()):
            result = evaluate_detectors(self.test, self.noisy, [[100, 300], [100]], 360)
        result.insert(0, "run_id", "unit-run")
        validate_pairs(result, self.test, 360, 0, "unit-run")
        summary = aggregate_counts(result, ["detector"])
        self.assertTrue(summary.run_id.eq("unit-run").all())
        with self.assertRaises(ValueError):
            validate_pairs(result.iloc[:-1], self.test, 360, 0, "unit-run")
        mixed = result.copy()
        mixed.loc[0, "run_id"] = "old-run"
        with self.assertRaises(ValueError):
            validate_pairs(mixed, self.test, 360, 0, "unit-run")
        with self.assertRaises(ValueError):
            aggregate_counts(mixed, ["detector"])


if __name__ == "__main__":
    unittest.main()
