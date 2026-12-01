"""Regression checks for data generation and the published noise-window audit."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.audit_noise_overlap import audit
from src.make_dataset import cli

DATA = Path(__file__).resolve().parents[1] / "data"


class ReleaseProtocolTests(unittest.TestCase):
    def test_data_cli_requires_opt_in_to_replace_the_archive(self):
        archive = DATA / "processed"
        with patch("src.make_dataset.main") as generate:
            cli([])
            generate.assert_called_once_with(42, DATA / "processed_candidate")
            generate.reset_mock()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(["--out", str(archive)])
            generate.assert_not_called()
            cli(["--out", str(archive), "--replace-published"])
            generate.assert_called_once_with(42, archive)

    def test_touching_windows_and_multiple_training_matches(self):
        frame = pd.DataFrame({"noise_type": ["bw"] * 4, "pair_id": range(4),
                              "split": ["train", "train", "test", "test"],
                              "noise_start": [0, 1, 11, 6]})
        result = audit(frame, seg_len=10, fs=1).iloc[0]
        self.assertEqual((result.test_windows, result.any_overlap, result.at_least_5s), (2, 1, 1))

    def test_archived_noise_intervals(self):
        frame = pd.read_csv(DATA / "processed/manifest.csv")
        meta = json.loads((DATA / "processed/meta.json").read_bytes())
        counts = audit(frame, meta["seg_len"], meta["fs"]).set_index("noise_type")
        self.assertEqual(counts.to_dict("index"), {
            n: dict(test_windows=240, any_overlap=any_count, at_least_5s=long_count)
            for n, any_count, long_count in [("bw", 240, 228), ("ma", 234, 216), ("em", 239, 225)]
        })
        pair = frame.set_index("pair_id").loc[[8, 2348]]
        self.assertEqual(pair.noise_type.tolist(), ["em", "em"])
        self.assertEqual(pair.split.tolist(), ["train", "test"])
        self.assertEqual(meta["seg_len"] - abs(pair.noise_start.iloc[0] - pair.noise_start.iloc[1]), 3599)
