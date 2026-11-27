"""Notebook 9.4: eşit sıralar, sıra dönüşleri ve eşleştirilmiş yöntem farkı."""

import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from itertools import combinations


class SNRRankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads((Path(__file__).resolve().parents[1]
                               / "notebooks/02_modelleme.ipynb").read_text(encoding="utf-8"))
        cls.namespace = {"np": np, "pd": pd, "combinations": combinations}
        for tag in ("snr-ranking-summary", "snr-ranking-reversals"):
            cells = [c for c in notebook["cells"] if tag in c.get("metadata", {}).get("tags", [])]
            if len(cells) != 1:
                raise AssertionError(f"Tek bir {tag} hücresi gerekli.")
            for node in ast.parse("".join(cells[0]["source"])).body:
                if isinstance(node, ast.FunctionDef):
                    exec(compile(ast.Module(body=[node], type_ignores=[]),
                                 "<notebook-snr-ranking>", "exec"), cls.namespace)

    def test_descending_rank_preserves_exact_ties(self):
        summary = pd.DataFrame({
            "noise_type": ["bw"] * 3, "snr_db": [-6] * 3,
            "method": ["a", "b", "c"], "snr_imp_mean_db": [3.0, 3.0, -2.0],
        })
        scores, ranks = self.namespace["snr_ranking_tables"](summary)
        np.testing.assert_allclose(ranks.loc[("bw", -6)], [1.5, 1.5, 3.0])
        self.assertEqual(scores.loc[("bw", -6), "c"], -2)

    def test_known_order_reversal_and_endpoint_counts(self):
        index = pd.MultiIndex.from_product([["em"], [12, 6, 0, -6]], names=["noise_type", "snr_db"])
        scores = pd.DataFrame({"a": [3, 3, 1, 1], "b": [2, 2, 3, 3], "c": [1, 1, 2, 2]}, index=index)
        result = self.namespace["snr_order_reversals"](scores, [12, 6, 0, -6])
        counts = result.groupby(["from_snr", "to_snr"])["reversed"].sum()
        self.assertEqual(len(result), 12)  # 3 yöntem çifti x 4 geçiş.
        self.assertEqual(counts.loc[(12, 6)], 0)
        self.assertEqual(counts.loc[(6, 0)], 2)
        self.assertEqual(counts.loc[(0, -6)], 0)
        self.assertEqual(counts.loc[(12, -6)], 2)
        pair = result[(result.method_a == "a") & (result.method_b == "b")
                      & (result.from_snr == 12) & (result.to_snr == -6)].iloc[0]
        self.assertEqual((pair.delta_from_db, pair.delta_to_db), (1, -2))

    def test_tiny_difference_is_not_a_reversal_and_bad_grid_fails(self):
        index = pd.MultiIndex.from_product([["ma"], [12, -6]], names=["noise_type", "snr_db"])
        scores = pd.DataFrame({"a": [1.0, -5e-10], "b": [0.0, 0.0]}, index=index)
        result = self.namespace["snr_order_reversals"](scores, [12, -6])
        self.assertEqual(len(result), 1)
        self.assertFalse(result.reversed.any())
        for levels in ([12, 6, -6], [-6, 12], [12, 12]):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                self.namespace["snr_order_reversals"](scores, levels)
        for tolerance in (-1, np.nan):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                self.namespace["snr_order_reversals"](scores, [12, -6], tolerance_db=tolerance)

    def test_pairwise_gap_matches_ids_and_keeps_losses_and_ties(self):
        rows = []
        for method, values in (("dae", [3., 0., 1.]), ("bandpass", [1., 1., 1.])):
            for pair_id, value in zip((11, 22, 33), values):
                rows.append({"method": method, "pair_id": pair_id, "record": "119",
                             "noise_type": "em", "snr_db": -6, "snr_imp": value})
        frame = pd.DataFrame(rows).sample(frac=1, random_state=42)
        pairs = self.namespace["snr_paired_method_gap"](frame)
        self.assertEqual(pairs.pair_id.tolist(), [11, 22, 33])
        np.testing.assert_allclose(pairs.delta_db, [2, -1, 0])
        self.assertEqual((pairs.win.sum(), pairs.loss.sum(), pairs.tie.sum()), (1, 1, 1))
        with self.assertRaises(ValueError):
            self.namespace["snr_paired_method_gap"](frame.iloc[:-1])

    def test_missing_method_score_cannot_silently_disappear(self):
        summary = pd.DataFrame({
            "noise_type": ["bw"] * 3, "snr_db": [12, 12, -6],
            "method": ["a", "b", "a"], "snr_imp_mean_db": [1., 2., 3.],
        })
        with self.assertRaises(ValueError):
            self.namespace["snr_ranking_tables"](summary)


if __name__ == "__main__":
    unittest.main()
