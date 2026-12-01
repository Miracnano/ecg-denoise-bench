"""Benchmark eşleşmeleri ve kaydedilmiş DAE'nin notebook ile uyumu."""

import argparse
import ast
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.benchmark import (ROOT, evaluate_pairs, metric_validity, parse_methods,
                           archive_metric_matches, file_hash, main, output_paths,
                           save_benchmark_results, load_dataset, publish_output)
from src.model import DAEDenoiser, normalize
from src.summarize import summarize_results


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.clean = np.array([[1, -1, 1, -1], [2, -2, 2, -2]], dtype=np.float32)
        # pair_id != clean_idx: yanlış hedef eşleştirmesini yakala.
        self.noisy = np.array([[1.5, -.5, 1.5, -.5], [3, -1, 3, -1],
                               [2.5, -1.5, 2.5, -1.5]], dtype=np.float32)
        self.ref = np.zeros_like(self.noisy)
        self.test = pd.DataFrame([
            {"pair_id": 1, "clean_idx": 1, "record": "119", "seg_idx": 0,
             "split": "test", "noise_type": "ma", "snr_db": 6},
            {"pair_id": 2, "clean_idx": 1, "record": "119", "seg_idx": 0,
             "split": "test", "noise_type": "bw", "snr_db": 12},
        ])

    def run_pairs(self, methods, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return evaluate_pairs(self.test, self.clean, self.noisy, self.ref, 360,
                                  methods, **kwargs)

    def test_cli_rejects_unsafe_output_paths_before_loading_data(self):
        for path in (ROOT / "README.md", ROOT / "app.py", ROOT / "benchmark.csv",
                     ROOT / "results" / "summary_method_noise_snr.csv",
                     ROOT / "results" / "dae.pt", ROOT / "results" / "rpeak_pairs.csv",
                     ROOT / "results" / "detector_pairs.csv", ROOT / "results" / "alternative.csv",
                     ROOT / "results" / "experiments" / "dae_training_history.csv",
                     ROOT / "results" / "reports" / "results.csv",
                     ROOT / "results" / "figures" / "en" / "results.csv"):
            with self.subTest(path=path), patch("src.benchmark.load_dataset") as load:
                with self.assertRaises(ValueError):
                    main(["--out", str(path)])
                load.assert_not_called()

    def test_partial_run_preserves_published_csv(self):
        published = ROOT / "results/results.csv"
        digest = file_hash(published)
        for args in ([], ["--out", str(published)]):
            with self.subTest(args=args), patch("src.benchmark.load_dataset") as load:
                with self.assertRaisesRegex(ValueError, "--out"):
                    main(["--methods", "bandpass", *args])
                load.assert_not_called()
                self.assertEqual(file_hash(published), digest)

    def test_separate_run_targets_keep_their_own_benchmark_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            external = Path(directory)
            for target in (ROOT / "results" / "results.csv",
                           ROOT / "results" / "experiment" / "results.csv",
                           external / "custom.csv"):
                with self.subTest(target=target):
                    destinations = output_paths(target, ROOT / "data", ROOT / "results/dae.pt",
                                                ROOT / "results/dae_training_meta.json")
                    self.assertEqual(destinations[0], target)
                    self.assertIn(target.parent / "benchmark_meta.json", destinations)
                    self.assertTrue(all(path.is_relative_to(target.parent) for path in destinations))
            for name in ("rpeak_pairs.csv", "detector_pairs.csv"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    output_paths(external / name, ROOT / "data", ROOT / "results/dae.pt",
                                 ROOT / "results/dae_training_meta.json")

    def test_archived_dae_metrics_allow_measured_cpu_variation_only(self):
        # Linux/Python 3.12, çift 1686; sıfıra yakın SNR için de aynı mutlak sınır.
        archived = np.array([-0.477503945, 0.0])
        measured = np.array([-0.477504340, 1.3e-6])
        for metric in ("snr_out", "snr_imp"):
            np.testing.assert_array_equal(archive_metric_matches("dae", metric, measured, archived),
                                          [True, True])
            self.assertFalse(archive_metric_matches("dae", metric, 2.1e-6, 0.0))
            self.assertFalse(archive_metric_matches("dae", metric, -0.4776, archived[0]))
            self.assertFalse(archive_metric_matches("bandpass", metric, measured[0], archived[0]))
        self.assertTrue(archive_metric_matches("dae", "prd", 100.00002, 100.0))
        self.assertFalse(archive_metric_matches("dae", "prd", 100.00004, 100.0))
        for metric in ("snr_in", "rmse", "corr"):
            self.assertFalse(archive_metric_matches("dae", metric, measured[0], archived[0]))

    def test_all_methods_see_same_test_pairs_and_correct_targets(self):
        identity = lambda x, fs, ref: x
        results = self.run_pairs({"one": identity, "two": identity})
        self.assertEqual(len(results), 4)
        for _, group in results.groupby("method"):
            self.assertEqual(group.pair_id.tolist(), [1, 2])
            self.assertEqual(group.clean_idx.tolist(), [1, 1])
            np.testing.assert_array_equal(group.snr_imp, [0, 0])
            np.testing.assert_array_equal(group.rmse, [1.0, 0.5])
        self.assertFalse(results.duplicated(["method", "pair_id"]).any())

    def test_method_mutation_cannot_change_dataset_or_metric_input(self):
        original_x, original_ref = self.noisy.copy(), self.ref.copy()

        def mutating(x, fs, ref):
            x[:] = 0
            ref[:] = 5
            return x

        results = self.run_pairs({"mutating": mutating})
        np.testing.assert_array_equal(self.noisy, original_x)
        np.testing.assert_array_equal(self.ref, original_ref)
        np.testing.assert_array_equal(results.rmse, [2, 2])

    def test_timing_excludes_warmup_and_metrics(self):
        calls = []

        def identity(x, fs, ref):
            calls.append(x.copy())
            return x

        with patch("src.benchmark.time.perf_counter", side_effect=[1.0, 1.25, 2.0, 2.5]):
            result = self.run_pairs({"identity": identity})
        self.assertEqual(len(calls), 3)  # 1 ısınma + 2 ölçüm.
        np.testing.assert_array_equal(result.time_ms, [250.0, 500.0])

    def test_retained_outputs_follow_test_pair_order(self):
        with contextlib.redirect_stdout(io.StringIO()):
            results, outputs = evaluate_pairs(
                self.test, self.clean, self.noisy, self.ref, 360,
                {"identity": lambda x, fs, ref: x}, return_outputs=True,
            )
        np.testing.assert_array_equal(outputs["identity"], self.noisy[[1, 2]])
        self.assertEqual(results.pair_id.tolist(), [1, 2])

    def test_rejects_train_rows_and_empty_test(self):
        for frame in (self.test.iloc[:0], self.test.assign(split="train")):
            with self.assertRaises(ValueError):
                evaluate_pairs(frame, self.clean, self.noisy, self.ref, 360, {})

    def test_invalid_output_fails_with_pair_context(self):
        for bad in (np.zeros(3, np.float32), np.zeros(4, np.float64),
                    np.full(4, np.nan, np.float32)):
            with self.subTest(output=repr(bad)):
                with self.assertRaisesRegex(RuntimeError, "method=broken, pair_id=1"):
                    self.run_pairs({"broken": lambda x, fs, ref: bad}, warmup=False)

    def test_nonfinite_metric_audit(self):
        results = self.run_pairs({"constant": lambda x, fs, ref: np.zeros_like(x)})
        audit = metric_validity(results)
        correlation = audit[audit.metric == "corr"]
        self.assertTrue(correlation.nan_count.eq(1).all())
        self.assertTrue(correlation.finite_count.eq(0).all())

    def test_method_names_are_explicit_and_unique(self):
        self.assertEqual(parse_methods("bandpass, dae"), ["bandpass", "dae"])
        for text in ("", "unknown", "dae,dae", "bandpass,"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_methods(text)


class DAELoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        path = Path(__file__).resolve().parents[1] / "notebooks" / "02_modelleme.ipynb"
        nb = json.loads(path.read_text(encoding="utf-8"))
        setup = next(c for c in nb["cells"] if "autoencoder-setup" in c.get("metadata", {}).get("tags", []))
        cls.notebook_ns = {"np": np, "torch": torch, "nn": nn}
        for node in ast.walk(ast.parse("".join(setup["source"]))):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in ("normalize", "ConvDAE"):
                exec(compile(ast.Module(body=[node], type_ignores=[]), "<notebook-model>", "exec"), cls.notebook_ns)

    def test_checkpoint_loader_matches_notebook_inference_exactly(self):
        torch.manual_seed(42)
        notebook_model = self.notebook_ns["ConvDAE"]().eval()
        x = np.random.default_rng(42).normal(size=3600).astype(np.float32)
        original = x.copy()
        xn, mu, sd = self.notebook_ns["normalize"](x)
        np.testing.assert_array_equal(normalize(x)[0], xn)
        with torch.no_grad():
            expected = notebook_model(torch.tensor(xn).view(1, 1, -1)).numpy().ravel()
        expected = (expected * sd + mu).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "dae.pt"
            torch.save(notebook_model.state_dict(), checkpoint)
            loaded = DAEDenoiser(checkpoint)
            np.testing.assert_array_equal(loaded(x, 360), expected)
            np.testing.assert_array_equal(x, original)
            self.assertEqual(loaded(x, 360).dtype, np.float32)
            self.assertTrue(np.isfinite(loaded(np.zeros_like(x), 360)).all())
            for bad, fs in ((x, 250), (x[:-1], 360), (np.full_like(x, np.nan), 360)):
                with self.assertRaises(ValueError):
                    loaded(bad, fs)


class SharedOutputTests(unittest.TestCase):
    def test_publish_preserves_bytes_and_resets_windows_file_permissions(self):
        import os
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "staged.png"
            target = Path(directory) / "published.png"
            source.write_bytes(b"unchanged-artifact")
            with patch("src.benchmark.subprocess.run") as command:
                publish_output(source, target)
            self.assertEqual(target.read_bytes(), b"unchanged-artifact")
            self.assertFalse(source.exists())
            if os.name == "nt":
                command.assert_called_once_with(
                    ["icacls", str(target.resolve()), "/reset", "/Q"],
                    check=True, capture_output=True, text=True,
                )
            else:
                command.assert_not_called()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        clean = np.array([[1, -1, 1, -1], [2, -2, 2, -2]], dtype=np.float32)
        rows, noisy = [], []
        for clean_idx, record in enumerate(("100", "119")):
            for noise in ("ma", "bw"):
                noisy.append(clean[clean_idx] + np.sqrt(np.mean(clean[clean_idx] ** 2) / 10 ** .6))
                rows.append({"pair_id": len(rows), "clean_idx": clean_idx, "record": record,
                             "seg_idx": 0, "split": "train" if clean_idx == 0 else "test",
                             "noise_type": noise, "snr_db": 6})
        np.save(self.data / "clean.npy", clean)
        np.save(self.data / "noisy.npy", np.array(noisy, dtype=np.float32))
        np.save(self.data / "noise_ref.npy", np.ones((4, 4), dtype=np.float32))
        pd.DataFrame(rows).to_csv(self.data / "manifest.csv", index=False)
        (self.data / "rpeaks.json").write_text("[[], []]", encoding="utf-8")
        hashes = {p.name: file_hash(p) for p in self.data.iterdir()}
        import hashlib
        meta = {"synthetic": False, "file_sha256": hashes,
                "dataset_id": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                "clean_count": 2, "pair_count": 4, "seg_len": 4, "fs": 360, "seed": 42,
                "records": ["100", "119"], "test_records": ["119"],
                "noise_types": ["ma", "bw"], "snr_levels": [6]}
        (self.data / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @staticmethod
    def identity_methods(names, *args):
        return {name: lambda x, fs, ref: x for name in names}, None

    def check_bundle(self, directory, origin):
        import matplotlib
        result = pd.read_csv(directory / "results.csv", dtype={"record": str}, float_precision="round_trip")
        meta = json.loads((directory / "benchmark_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["origin"], origin)
        self.assertEqual(meta["results_sha256"], file_hash(directory / "results.csv"))
        timing = pd.read_csv(directory / "timing_summary.csv")
        for row in timing.itertuples():
            self.assertAlmostEqual(row.mean_time_ms, result.loc[result.method == row.method, "time_ms"].mean())
        summary = pd.read_csv(directory / "summary_method_noise_snr.csv")
        self.assertEqual(len(summary), 4)
        audit = pd.read_csv(directory / "metric_validity.csv")
        self.assertTrue(audit.total_count.eq(audit.finite_count).all())
        for name in ("boxplot_method_noise.png", "line_method_snr.png"):
            self.assertGreater((directory / "figures" / name).stat().st_size, 1000)
        backend = matplotlib.get_backend()
        with contextlib.redirect_stdout(io.StringIO()):
            summarize_results(directory / "results.csv", directory)
        self.assertEqual(matplotlib.get_backend(), backend)
        return result

    def test_cli_and_actual_notebook_cell_share_export_and_keep_outputs(self):
        cli_dir, notebook_dir = self.root / "cli", self.root / "notebook"
        path = Path(__file__).resolve().parents[1] / "notebooks" / "02_modelleme.ipynb"
        nb = json.loads(path.read_text(encoding="utf-8"))
        cell = next(c for c in nb["cells"] if "benchmark-run" in c.get("metadata", {}).get("tags", []))
        ns = {"DATA_DIR": self.data, "RES_DIR": notebook_dir, "display": lambda value: None}
        with patch("src.benchmark.build_methods", side_effect=self.identity_methods), \
                patch("src.benchmark.METHOD_NAMES", ("bandpass", "wavelet")), \
                contextlib.redirect_stdout(io.StringIO()):
            main(["--data", str(self.data), "--out", str(cli_dir / "results.csv"),
                  "--methods", "bandpass,wavelet"])
            exec("".join(cell["source"]), ns)
        cli = self.check_bundle(cli_dir, "script")
        notebook = self.check_bundle(notebook_dir, "notebook")
        pd.testing.assert_frame_equal(cli.drop(columns="time_ms"), notebook.drop(columns="time_ms"))
        expected = np.load(self.data / "noisy.npy")[[2, 3]]
        for output in ns["outputs"].values():
            np.testing.assert_array_equal(output, expected)

        # Eski notebook CSV'sinde olmayan sütunlar manifestten doğrulanarak tamamlanır.
        meta, mf, _, _, _, hashes = load_dataset(self.data)
        legacy = notebook.drop(columns=["clean_idx", "split"])
        legacy["time_ms"] = 100.0
        with contextlib.redirect_stdout(io.StringIO()):
            save_benchmark_results(legacy, out=notebook_dir / "results.csv", data_dir=self.data,
                                   meta=meta, manifest=mf, hashes=hashes, origin="notebook_existing_results")
        refreshed = self.check_bundle(notebook_dir, "notebook_existing_results")
        self.assertTrue(refreshed.time_ms.eq(100).all())
        changed = pd.read_csv(notebook_dir / "summary_method_noise_snr.csv")
        self.assertTrue(changed.time_mean_ms.eq(100).all())

        # Rapor üretimi başarısızsa önceki dosyaların hiçbiri güncellenmemeli.
        before = {str(p.relative_to(notebook_dir)): file_hash(p)
                  for p in notebook_dir.rglob("*") if p.is_file()}
        with patch("src.summarize.draw_figures", side_effect=RuntimeError("plot failed")), \
                self.assertRaisesRegex(RuntimeError, "plot failed"):
            save_benchmark_results(legacy.assign(time_ms=200.0), out=notebook_dir / "results.csv",
                                   data_dir=self.data, meta=meta, manifest=mf, hashes=hashes)
        after = {str(p.relative_to(notebook_dir)): file_hash(p)
                 for p in notebook_dir.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

        # SHA-256 kontrolü dışarıdan değiştirilen sonuç dosyasını reddeder.
        with (notebook_dir / "results.csv").open("a", encoding="utf-8") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "özetiyle eşleşmiyor"):
            summarize_results(notebook_dir / "results.csv", notebook_dir)


if __name__ == "__main__":
    unittest.main()
