"""Notebook 9.6: split bütünlüğü, genelleme farkı ve gürültü aralıkları."""

import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


class DAEGeneralizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "notebooks/02_modelleme.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cls.namespace = {"np": np, "pd": pd}
        for tag in ("dae-generalization-evaluation", "dae-generalization-summary", "dae-generalization-records"):
            cells = [c for c in notebook["cells"] if tag in c.get("metadata", {}).get("tags", [])]
            if len(cells) != 1:
                raise AssertionError(f"Tek bir {tag} hücresi gerekli.")
            for node in ast.parse("".join(cells[0]["source"])).body:
                if isinstance(node, ast.FunctionDef):
                    exec(compile(ast.Module(body=[node], type_ignores=[]),
                                 "<notebook-generalization>", "exec"), cls.namespace)

    def setUp(self):
        self.manifest = pd.DataFrame({
            "pair_id": [10, 11, 12, 13], "clean_idx": [0, 1, 2, 3],
            "record": ["100", "101", "119", "119"], "seg_idx": [0, 0, 0, 1],
            "split": ["train", "train", "test", "test"], "noise_type": ["bw"] * 4,
            "snr_db": [6] * 4,
        })
        frames = []
        for method, gains in (("dae", [4., 6., -1., 3.]), ("ecg_clean", [2., 2., 0., 0.])):
            frame = self.manifest.copy()
            frame["method"] = method
            frame["snr_in"] = 6.
            frame["snr_imp"] = gains
            frame["snr_out"] = 6 + frame["snr_imp"]
            frame["rmse"] = 10 ** (-frame["snr_out"] / 20)
            frame["prd"] = 100 * frame["rmse"]
            frame["corr"] = 0.9
            frame["normalized_mse"] = frame["rmse"] ** 2
            frames.append(frame)
        self.frame = pd.concat(frames, ignore_index=True)
        self.methods = ["dae", "ecg_clean"]

    def test_train_test_coverage_and_record_separation(self):
        self.namespace["gen_validate_evaluation"](
            self.frame.sample(frac=1, random_state=42), self.manifest, self.methods,
        )
        for frame in (self.frame.iloc[:-1], pd.concat([self.frame, self.frame.iloc[[0]]]),
                      self.frame.assign(normalized_mse=np.nan)):
            with self.subTest(rows=len(frame)), self.assertRaises(ValueError):
                self.namespace["gen_validate_evaluation"](frame, self.manifest, self.methods)
        bad_manifest = self.manifest.copy()
        bad_manifest.loc[bad_manifest.split.eq("test"), "record"] = "100"
        with self.assertRaisesRegex(ValueError, "kesişiyor"):
            self.namespace["gen_validate_evaluation"](self.frame, bad_manifest, self.methods)

    def test_gap_sign_and_missing_condition(self):
        gaps = self.namespace["gen_test_minus_train"](self.frame)
        row = gaps.loc[("dae", "bw", 6)]
        self.assertEqual((row["train"], row["test"], row["test_minus_train"]), (5., 1., -4.))
        missing = self.frame[~(self.frame.method.eq("dae") & self.frame.split.eq("test"))]
        with self.assertRaises(ValueError):
            self.namespace["gen_test_minus_train"](missing)

    def test_same_pair_reference_difference_is_distinct_from_raw_gap(self):
        paired = self.namespace["gen_relative_dae_gain"](
            self.frame.sample(frac=1, random_state=7), "ecg_clean",
        )
        self.assertEqual(paired.pair_id.tolist(), [10, 11, 12, 13])
        np.testing.assert_allclose(paired.delta_snr_db, [2, 4, -1, 3])
        means = paired.groupby("split").delta_snr_db.mean()
        self.assertEqual(means["test"] - means["train"], -2.)
        missing = self.frame.iloc[:-1]
        with self.assertRaises(ValueError):
            self.namespace["gen_relative_dae_gain"](missing, "ecg_clean")
        wrong = self.frame.copy()
        wrong.loc[wrong.method.eq("ecg_clean"), "split"] = "test"
        with self.assertRaises(ValueError):
            self.namespace["gen_relative_dae_gain"](wrong, "ecg_clean")

    def test_summary_keeps_distribution_and_worsening_visible(self):
        table = self.namespace["gen_metric_summary"](self.frame, ["method", "split"])
        test = table.loc[("dae", "test")]
        self.assertEqual(test.pair_count, 2)
        self.assertEqual(test.record_count, 1)
        self.assertEqual(test.snr_imp_mean_db, 1.)
        self.assertEqual(test.snr_imp_median_db, 1.)
        self.assertEqual(test.worsening_percent, 50.)
        self.assertEqual((test.snr_imp_q25_db, test.snr_imp_q75_db), (0., 2.))
        with self.assertRaises(ValueError):
            self.namespace["gen_metric_summary"](self.frame.assign(prd=np.inf), ["method", "split"])

    def test_noise_overlap_uses_half_open_intervals_and_noise_identity(self):
        manifest = pd.DataFrame({
            "noise_type": ["bw"] * 5 + ["em"] * 2,
            "split": ["train", "train", "test", "test", "test", "train", "test"],
            "noise_start": [0, 20, 10, 19, 0, 0, 10],
        })
        table = self.namespace["gen_noise_overlap"](manifest, 10)
        # [10,20), [0,10) ve [20,30) aralıklarına yalnız dokunur; kesişmez.
        self.assertEqual(table.loc["bw", "test_pairs_with_any_train_overlap"], 2)
        self.assertEqual(table.loc["bw", "test_pairs_with_identical_start"], 1)
        self.assertEqual(table.loc["em", "test_pairs_with_any_train_overlap"], 0)
        with self.assertRaises(ValueError):
            self.namespace["gen_noise_overlap"](manifest, 0)


if __name__ == "__main__":
    unittest.main()
