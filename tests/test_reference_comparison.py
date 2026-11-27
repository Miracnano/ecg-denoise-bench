"""Notebook 9.3: eşleştirme, fark yönü ve kazanma sayımı."""

import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


class ReferenceComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "02_modelleme.ipynb"
        nb = json.loads(path.read_text(encoding="utf-8"))
        cells = [c for c in nb["cells"] if "ecg-reference-pairs" in c.get("metadata", {}).get("tags", [])]
        if len(cells) != 1:
            raise AssertionError("Tek bir 9.3 eşleştirme hücresi gerekli.")
        cls.namespace = {"np": np, "pd": pd}
        for node in ast.parse("".join(cells[0]["source"])).body:
            if isinstance(node, ast.FunctionDef):
                exec(compile(ast.Module(body=[node], type_ignores=[]), "<notebook-reference>", "exec"), cls.namespace)

    def setUp(self):
        rows = []
        for method in ("ecg_clean", "bandpass"):
            for i, gain in enumerate((6.020599913279624, -6.020599913279624, 0.0)):
                improvement = 0.0 if method == "ecg_clean" else gain
                error = 10 ** (-(6 + improvement) / 20)
                rows.append({
                    "method": method, "pair_id": 1680 + i, "clean_idx": 140 + i,
                    "record": "119", "seg_idx": i, "split": "test", "noise_type": "ma", "snr_db": 6,
                    "snr_in": 6.0, "snr_out": 6 + improvement, "snr_imp": improvement,
                    "rmse": error, "prd": 100 * error, "corr": 0.9,
                })
        self.results = pd.DataFrame(rows)

    def compare(self, frame):
        return self.namespace["compare_with_ecg_clean"](frame)

    def test_pairing_uses_ids_even_if_rows_are_shuffled(self):
        paired = self.compare(self.results.sample(frac=1, random_state=7))
        self.assertEqual(paired.pair_id.tolist(), [1680, 1681, 1682])
        self.assertEqual(paired.outcome.tolist(), ["win", "loss", "tie"])
        self.assertEqual(set(paired.method), {"bandpass"})
        self.assertGreater(paired.iloc[0].rmse_reduction_mv, 0)
        self.assertLess(paired.iloc[1].prd_reduction_pct, 0)

    def test_summary_mean_is_distinct_from_win_rate(self):
        paired = self.compare(self.results)
        summary = self.namespace["summarize_reference_comparison"](paired, ["method"]).iloc[0]
        self.assertEqual((summary.wins, summary.losses, summary.ties), (1, 1, 1))
        self.assertAlmostEqual(summary.delta_snr_mean_db, 0.0)
        self.assertAlmostEqual(summary.win_percent, 100 / 3)

    def test_missing_duplicate_wrong_identity_and_nonfinite_rows_fail(self):
        bad_cases = [self.results.iloc[:-1], pd.concat([self.results, self.results.iloc[[0]]])]
        wrong = self.results.copy()
        wrong.loc[wrong.method == "bandpass", "record"] = "121"
        bad_cases.append(wrong)
        bad_cases.append(self.results.assign(split="train"))
        nonfinite = self.results.copy()
        nonfinite.loc[0, "snr_imp"] = np.nan
        bad_cases.append(nonfinite)
        inconsistent = self.results.copy()
        inconsistent.loc[3, "snr_in"] = 0.0
        bad_cases.append(inconsistent)
        for frame in bad_cases:
            with self.subTest(rows=len(frame)):
                with self.assertRaises(ValueError):
                    self.compare(frame)

    def test_tiny_numerical_difference_counts_as_tie(self):
        frame = self.results.copy()
        row = (frame.method == "bandpass") & (frame.pair_id == 1682)
        frame.loc[row, "snr_imp"] = 5e-10
        frame.loc[row, "snr_out"] += 5e-10
        paired = self.compare(frame)
        self.assertEqual(paired.loc[paired.pair_id == 1682, "outcome"].iloc[0], "tie")


if __name__ == "__main__":
    unittest.main()
