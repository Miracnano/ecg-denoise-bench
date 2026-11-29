"""Notebook'taki Welch bant hesabını bilinen frekanslarla doğrula."""

import ast
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.signal import welch


class NoisePSDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "02_modelleme.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = [c for c in notebook["cells"]
                 if "noise-band-calculation" in c.get("metadata", {}).get("tags", [])]
        if len(cells) != 1:
            raise AssertionError("Tek bir bant hesaplama hücresi gerekli.")
        node = next(node for node in ast.parse("".join(cells[0]["source"])).body
                    if isinstance(node, ast.FunctionDef) and node.name == "estimate_noise_psd")
        cls.namespace = {"np": np, "noise_welch": welch}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<notebook-psd>", "exec"), cls.namespace)

    def estimate(self, samples):
        return self.namespace["estimate_noise_psd"](samples, fs=360)

    def test_constant_signal_is_in_low_band(self):
        frequencies, density, percentages = self.estimate(np.ones(3600))
        np.testing.assert_allclose(percentages, [100, 0, 0], atol=1e-10)
        self.assertAlmostEqual(float(density.sum() * (frequencies[1] - frequencies[0])), 1.0)

    def test_known_two_tone_power_ratio_and_scale_invariance(self):
        time = np.arange(3600) / 360
        # Welch frekans ızgarasına tam oturan iki ton: güç oranı 1:4.
        signal = np.sin(2 * np.pi * (360 * 32 / 2048) * time)
        signal += 2 * np.sin(2 * np.pi * (360 * 384 / 2048) * time)
        frequencies, density, percentages = self.estimate(signal)
        np.testing.assert_allclose(percentages, [0, 20, 80], atol=1e-9)
        f_scaled, p_scaled, fractions_scaled = self.estimate(1000 * signal)
        np.testing.assert_array_equal(frequencies, f_scaled)
        np.testing.assert_allclose(density, p_scaled, atol=1e-12)
        np.testing.assert_allclose(percentages, fractions_scaled, atol=1e-10)

    def test_invalid_and_zero_power_inputs_are_rejected(self):
        for signal in (np.zeros(3600), np.full(3600, np.nan), np.ones((2, 3600)), np.ones(100)):
            with self.subTest(shape=signal.shape):
                with self.assertRaises(ValueError):
                    self.estimate(signal)

    def test_noise_report_editions_and_original_outputs_match_their_hashes(self):
        results = Path(__file__).resolve().parents[1] / "results"
        meta = json.loads((results / "noise_analysis_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(set(meta["published_report_sha256"]),
                         {"noise_type_analysis.md", "noise_type_analysis.en.md"})
        original_report = "reports/noise_type_analysis.2026-10-27.md"
        self.assertEqual(meta["output_sha256"][original_report],
                         "45c0050f463ffef5dc022da97b7b6b3b7b0c6dd76cedb4ec1cfc4cf1578f0d98")
        for group in ("output_sha256", "published_report_sha256"):
            for name, expected in meta[group].items():
                with self.subTest(name=name):
                    self.assertEqual(hashlib.sha256((results / name).read_bytes()).hexdigest(), expected)

    def test_plot_cell_uses_calculated_psd_instead_of_a_png(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "02_modelleme.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = [c for c in notebook["cells"]
                 if "noise-spectrum-plot" in c.get("metadata", {}).get("tags", [])]
        self.assertEqual(len(cells), 1)
        tree = ast.parse("".join(cells[0]["source"]))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        self.assertTrue(any(isinstance(node.func, ast.Attribute) and node.func.attr == "loglog"
                            for node in calls))
        self.assertFalse(any(isinstance(node.func, ast.Name) and node.func.id == "Image"
                             for node in calls))
        self.assertFalse(any(isinstance(node.func, ast.Attribute) and node.func.attr in ("imread", "savefig")
                             for node in calls))


if __name__ == "__main__":
    unittest.main()
