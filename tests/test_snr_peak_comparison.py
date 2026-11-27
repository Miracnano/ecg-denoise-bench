"""Notebook 9.5: aynı çiftler, sayım ağırlıkları, NaN ve ortak liderler."""

import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


class SNRPeakComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "notebooks/02_modelleme.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cls.namespace = {"np": np, "pd": pd}
        for tag in ("snr-peak-inputs", "snr-peak-conditions"):
            cells = [c for c in notebook["cells"] if tag in c.get("metadata", {}).get("tags", [])]
            if len(cells) != 1:
                raise AssertionError(f"Tek bir {tag} hücresi gerekli.")
            for node in ast.parse("".join(cells[0]["source"])).body:
                if isinstance(node, ast.FunctionDef):
                    exec(compile(ast.Module(body=[node], type_ignores=[]),
                                 "<notebook-snr-peaks>", "exec"), cls.namespace)

    def setUp(self):
        self.methods = ["bandpass", "dae"]
        self.annotations = [list(range(10)), [10, 20]]
        self.test = pd.DataFrame({
            "pair_id": [11, 22], "clean_idx": [0, 1], "record": ["119", "121"],
            "noise_type": ["ma", "em"], "snr_db": [-6, 6],
        })
        rows = []
        for method in self.methods + ["noisy"]:
            for pair_id, record, noise, snr, tp, fn in (
                (11, "119", "ma", -6, 8, 2), (22, "121", "em", 6, 0, 2),
            ):
                rows.append({
                    "method": method, "pair_id": pair_id, "record": record,
                    "noise_type": noise, "snr_db": snr, "tol_samples": 18,
                    "edge_margin_samples": 0, "tp": tp, "fp": 0, "fn": fn,
                    "sensitivity": tp / (tp + fn), "ppv": 1.0 if tp else np.nan,
                })
        self.peaks = pd.DataFrame(rows)

    def validate(self, frame):
        return self.namespace["joint_validate_peak_pairs"](
            frame, self.test, self.annotations, self.methods,
        )

    def test_id_alignment_keeps_undefined_ratios_without_mutation(self):
        shuffled = self.peaks.sample(frac=1, random_state=42)
        original = shuffled.copy(deep=True)
        validated = self.validate(shuffled)
        self.assertEqual(validated.ppv.isna().sum(), 3)
        pd.testing.assert_frame_equal(shuffled, original)
        summary = self.namespace["joint_count_summary"](validated, ["method"])
        self.assertAlmostEqual(summary.loc["bandpass", "sensitivity"], 8 / 12)
        self.assertEqual(summary.loc["bandpass", "ppv"], 1.0)
        self.assertAlmostEqual(summary.loc["bandpass", "f1"], 16 / 20)
        # 0.8 ve 0 oranlarının ortalaması 0.4; toplam oranı 8/12 olmalı.
        self.assertNotAlmostEqual(summary.loc["bandpass", "sensitivity"], 0.4)

    def test_bad_coverage_identity_protocol_and_counts_are_rejected(self):
        cases = [self.peaks.iloc[:-1], pd.concat([self.peaks.iloc[:-1], self.peaks.iloc[[0]]])]
        for column, value in (("tol_samples", 17), ("edge_margin_samples", 18),
                              ("record", "123"), ("pair_id", 999), ("fn", 1),
                              ("tp", -1), ("sensitivity", 0.1)):
            changed = self.peaks.copy()
            changed.loc[0, column] = value
            cases.append(changed)
        fractional = self.peaks.astype({"tp": float})
        fractional.loc[0, "tp"] = 7.5
        cases.append(fractional)
        for frame in cases:
            with self.subTest(rows=len(frame)), self.assertRaises(ValueError):
                self.validate(frame)

    def test_nan_ppv_is_valid_only_when_no_peaks_were_detected(self):
        frame = self.peaks.copy()
        frame.loc[0, "ppv"] = np.nan
        with self.assertRaises(ValueError):
            self.validate(frame)
        frame = self.peaks.copy()
        frame.loc[1, "ppv"] = 0.0
        with self.assertRaises(ValueError):
            self.validate(frame)

    def test_empty_detection_and_annotation_ratios_stay_undefined(self):
        empty = pd.DataFrame({"method": ["a"], "pair_id": [0], "tp": [0], "fp": [0], "fn": [0]})
        result = self.namespace["joint_count_summary"](empty, ["method"])
        self.assertTrue(result.loc["a", ["sensitivity", "ppv", "f1"]].isna().all())

    def test_leaders_keep_ties_and_separate_sensitivity_from_ppv(self):
        scores = pd.DataFrame({
            "noise_type": ["ma"] * 3, "snr_db": [6] * 3, "method": ["a", "b", "c"],
            "snr_imp_mean_db": [3., 2., 1.], "sensitivity": [1., 1., 0.9],
            "ppv": [0.8, 0.9, 1.], "f1": [0.85, 0.94, 0.95],
        })
        row = self.namespace["joint_leader_table"](scores, ["noise_type", "snr_db"]).iloc[0]
        self.assertEqual(row.snr_leader, "a")
        self.assertEqual(row.sensitivity_leaders, "a, b")
        self.assertEqual(row.ppv_leaders, "c")
        self.assertTrue(row.snr_in_sensitivity_leaders)
        self.assertFalse(row.snr_in_ppv_leaders)
        scores["ppv"] = np.nan
        row = self.namespace["joint_leader_table"](scores, ["noise_type", "snr_db"]).iloc[0]
        self.assertEqual(row.ppv_leaders, "tanımsız")
        self.assertFalse(row.snr_in_ppv_leaders)


if __name__ == "__main__":
    unittest.main()
