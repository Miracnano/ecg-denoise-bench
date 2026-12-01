"""Raporun tüm yöntemlerde aynı çiftleri karşılaştırdığını doğrular."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.summarize import FIGURE_PATHS, SUMMARY_CSV, main, make_summary, sha256, validate_results


class SummaryTests(unittest.TestCase):
    def setUp(self):
        values = [2.0, -1.0, 4.0, 0.0, -2.0, -4.0, 3.0, 1.0]
        rows = []
        for method in ("bandpass", "dae"):
            for pair_id, value in enumerate(values):
                rows.append({
                    "method": method, "pair_id": 1680 + pair_id,
                    "record": "119" if pair_id < 4 else "121", "seg_idx": pair_id,
                    "split": "test", "noise_type": "bw" if pair_id < 4 else "ma",
                    "snr_db": -6 if pair_id % 4 < 2 else 6,
                    "snr_in": 0.0, "snr_out": value, "snr_imp": value,
                    "rmse": 0.1, "prd": 25.0, "corr": 0.9, "time_ms": 3.0,
                })
        self.results = pd.DataFrame(rows)
        self.run_meta = {"methods": ["bandpass", "dae"], "test_pairs": 8,
                         "test_records": ["119", "121"]}
        self.dataset_meta = {"noise_types": ["bw", "ma"], "snr_levels": [-6, 6]}

    def test_balanced_summary_counts_mean_median_and_worsening(self):
        methods, noise_types, snr_levels, group_size = validate_results(
            self.results, self.run_meta, self.dataset_meta,
        )
        summary = make_summary(self.results, methods, noise_types, snr_levels)
        self.assertEqual((len(summary), group_size), (8, 2))
        target = summary[(summary.method == "bandpass") &
                         (summary.noise_type == "bw") & (summary.snr_db == -6)].iloc[0]
        self.assertEqual(target.pair_count, 2)
        self.assertEqual(target.snr_imp_mean_db, 0.5)
        self.assertEqual(target.snr_imp_median_db, 0.5)
        self.assertEqual(target.snr_imp_q25_db, -0.25)
        self.assertEqual(target.snr_imp_q75_db, 1.25)
        self.assertEqual(target.worsening_count, 1)

    def test_rejects_mismatched_pair_and_nonfinite_metrics(self):
        changed = self.results.copy()
        changed.loc[changed.method == "dae", "pair_id"] += 1
        with self.assertRaisesRegex(ValueError, "kimlikleri"):
            validate_results(changed, self.run_meta, self.dataset_meta)
        changed = self.results.copy()
        changed.loc[0, "snr_imp"] = np.nan
        with self.assertRaises(ValueError):
            validate_results(changed, self.run_meta, self.dataset_meta)
        changed = self.results.copy()
        changed.loc[0, "snr_imp"] = 9.0
        with self.assertRaisesRegex(ValueError, "SNR iyileşmesi"):
            validate_results(changed, self.run_meta, self.dataset_meta)

    def test_cli_keeps_each_run_summary_with_its_own_csv(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            data = root / "data/processed"
            data.mkdir(parents=True)
            (data / "meta.json").write_text(json.dumps({**self.dataset_meta, "dataset_id": "test"}),
                                            encoding="utf-8")
            published = root / "results"
            separate = published / "separate"
            separate.mkdir(parents=True)
            for folder, results, methods in (
                (published, self.results, self.run_meta["methods"]),
                (separate, self.results[self.results.method == "bandpass"], ["bandpass"]),
            ):
                source = folder / "results.csv"
                results.to_csv(source, index=False)
                meta = {**self.run_meta, "methods": methods, "dataset_id": "test",
                        "results_sha256": sha256(source)}
                (folder / "benchmark_meta.json").write_text(json.dumps(meta), encoding="utf-8")

            full = published / "full"
            full.mkdir()
            for name in ("results.csv", "benchmark_meta.json"):
                (full / name).write_bytes((published / name).read_bytes())
            paths = ("results.csv", SUMMARY_CSV, *FIGURE_PATHS)
            with patch("src.summarize.ROOT", root):
                self.assertEqual(len(main([])), 8)
                before = {path: sha256(published / path) for path in paths}
                self.assertEqual(len(main(["--results", str(separate / "results.csv")])), 4)
                self.assertEqual(len(pd.read_csv(separate / SUMMARY_CSV)), 4)
                self.assertTrue(all((separate / path).is_file() for path in FIGURE_PATHS))
                for source in (separate / "results.csv", full / "results.csv"):
                    with self.subTest(source=source), self.assertRaisesRegex(ValueError, "Ana results/"):
                        main(["--results", str(source), "--out-dir", str(published)])
                self.assertEqual({path: sha256(published / path) for path in paths}, before)


if __name__ == "__main__":
    unittest.main()
