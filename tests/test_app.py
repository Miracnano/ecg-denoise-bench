"""Streamlit seçimleri, aynı çift eşleştirmesi ve salt okunur çıkarım."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import app


class ViewerLogicTests(unittest.TestCase):
    def test_peak_detection_uses_inclusive_tolerance_and_one_to_one_matching(self):
        signal = np.ones(3600, dtype=np.float32)
        detected = np.array([18, 82, 118, 318, 3599])
        with patch.object(app.nk, "ecg_peaks", return_value=(None, {"ECG_R_Peaks": detected})) as detect:
            scored = app.score_peak_detection(signal, [0, 100, 300], 360)
        self.assertEqual((scored["tp"], scored["fp"], scored["fn"]), (3, 2, 0))
        self.assertEqual(detect.call_args.kwargs, {
            "sampling_rate": 360, "method": "neurokit", "correct_artifacts": False, "show": False,
        })
        self.assertEqual(len(detect.call_args.args[0]), 3600)

    def test_empty_detections_keep_fn_and_undefined_ppv_and_failures_are_visible(self):
        signal = np.ones(3600, dtype=np.float32)

        def mutating_detector(x, **kwargs):
            x[:] = 0
            return None, {"ECG_R_Peaks": np.array([], dtype=int)}

        with patch.object(app.nk, "ecg_peaks", side_effect=mutating_detector):
            scored = app.score_peak_detection(signal, [12, 100], 360)
        np.testing.assert_array_equal(signal, np.ones(3600))
        self.assertEqual((scored["tp"], scored["fp"], scored["fn"]), (0, 0, 2))
        self.assertEqual(scored["sensitivity"], 0.)
        self.assertTrue(np.isnan(scored["ppv"]))
        table = app.peak_metrics_table({"before": scored, "after": scored})
        self.assertTrue(table["PPV (%)"].isna().all())
        self.assertEqual(app.number(table.iloc[0]["PPV (%)"]), "Tanımsız")
        for invalid in (np.array([2.5]), np.array([4, 4]), np.array([3600])):
            with self.subTest(invalid=invalid), patch.object(app.nk, "ecg_peaks", return_value=(None, {"ECG_R_Peaks": invalid})):
                with self.assertRaises(RuntimeError):
                    app.score_peak_detection(signal, [12], 360)
        with patch.object(app.nk, "ecg_peaks", side_effect=RuntimeError("detector failed")):
            with self.assertRaisesRegex(RuntimeError, "detector failed"):
                app.score_peak_detection(signal, [12], 360)
        with patch.object(app.nk, "ecg_peaks", return_value=(None, {"ECG_R_Peaks": [20]})):
            no_reference = app.score_peak_detection(signal, [], 360)
        self.assertEqual(no_reference["fp"], 1)
        self.assertTrue(np.isnan(no_reference["sensitivity"]))
        self.assertEqual(no_reference["ppv"], 0.)

    def test_peak_selection_uses_clean_idx_and_full_signals(self):
        noisy = np.array([np.ones(3600) * i for i in range(3)], dtype=np.float32)
        output = np.ones(3600, dtype=np.float32) * 5
        mf = pd.DataFrame([{"pair_id": 2, "clean_idx": 4}])
        annotations = [[], [], [], [], [12, 100]]
        with patch.object(app, "viewer_data", return_value=({"fs": 360}, mf, None, noisy, None, {})), \
                patch.object(app, "viewer_annotations", return_value=annotations), \
                patch.object(app, "evaluate_selection", return_value=(output, {}, {})), \
                patch.object(app, "score_peak_detection", return_value={"tp": 2}) as score:
            evaluation = app.evaluate_peak_selection.__wrapped__((), "bandpass", (), 2)
        self.assertEqual(evaluation["reference_count"], 2)
        self.assertEqual(evaluation["tol_samples"], 18)
        self.assertEqual(score.call_count, 2)
        np.testing.assert_array_equal(score.call_args_list[0].args[0], noisy[2])
        np.testing.assert_array_equal(score.call_args_list[1].args[0], output)
        for call in score.call_args_list:
            self.assertEqual(call.args[1:], ([12, 100], 360))

    def test_detection_markers_use_each_panels_signal_not_clean_target(self):
        clean = np.zeros(400)
        noisy = np.arange(400, dtype=float)
        output = -noisy
        fig = app.comparison_figure(clean, noisy, output, 40, (2., 4.), [10], detected_peaks=([20], [30]))
        reference = [t for t in fig.data if t.name == "R anotasyonu · MIT-BIH"]
        detected = [t for t in fig.data if t.name == "R tespiti · neurokit"]
        self.assertTrue(all(float(t.y[0]) == 0 for t in reference))
        self.assertEqual([float(t.y[0]) for t in detected], [20., -30.])
        self.assertEqual([float(t.x[0]) for t in detected], [.5, .75])

    def test_output_only_detections_still_have_a_legend_entry(self):
        signal = np.arange(400, dtype=float)
        fig = app.comparison_figure(signal, signal, signal, 40, (0., 10.), detected_peaks=([], [100]))
        detected = [t for t in fig.data if t.name == "R tespiti · neurokit"]
        self.assertEqual(len(detected), 1)
        self.assertTrue(detected[0].showlegend)
        self.assertEqual(detected[0].yaxis, "y2")

    def test_manifest_selection_is_unique_and_uses_all_controls(self):
        mf = pd.DataFrame([
            {"pair_id": 11, "record": "119", "seg_idx": 0, "noise_type": "ma", "snr_db": 6},
            {"pair_id": 22, "record": "119", "seg_idx": 1, "noise_type": "ma", "snr_db": 6},
        ])
        self.assertEqual(app.select_pair(mf, "119", 1, "ma", 6).pair_id, 22)
        for frame, segment in ((mf, 4), (pd.concat([mf, mf.iloc[[0]]]), 0)):
            with self.subTest(segment=segment), self.assertRaises(ValueError):
                app.select_pair(frame, "119", segment, "ma", 6)

    def test_copies_inputs_and_resolves_clean_idx_separately_from_pair_id(self):
        clean = np.array([[1., -1., 1., -1.], [9., -9., 9., -9.]], dtype=np.float32)
        noisy = np.array([[0., 0., 0., 0.], [1., 1., 1., 1.], [3., -3., 3., -3.]], dtype=np.float32)
        ref = np.array([[1.] * 4, [2.] * 4, [3.] * 4], dtype=np.float32)
        original = [x.copy() for x in (clean, noisy, ref)]
        mf = pd.DataFrame([{"pair_id": 2, "clean_idx": 0}])

        def method(x, fs, reference):
            np.testing.assert_array_equal(x, original[1][2])
            np.testing.assert_array_equal(reference, original[2][2])
            x[:] = 0
            reference[:] = 0
            return x

        with patch.object(app, "viewer_data", return_value=({"fs": 360}, mf, clean, noisy, ref, {})), \
                patch.object(app, "viewer_method", return_value=method):
            _, before, after = app.evaluate_selection.__wrapped__((), "nlms", (), 2)
        self.assertEqual(before["rmse"], 2.)
        self.assertEqual(after["rmse"], 1.)
        for x, expected in zip((clean, noisy, ref), original):
            np.testing.assert_array_equal(x, expected)

    def test_zoom_keeps_full_signals_and_a_shared_amplitude_scale(self):
        t = np.arange(400) / 40
        clean = np.sin(t)
        noisy = clean + .5 * np.cos(3 * t)
        fig = app.comparison_figure(clean, noisy, clean * .9, 40, (2., 4.), [90, 120])
        self.assertTrue(all(len(trace.x) == 400 for trace in fig.data if trace.mode == "lines"))
        self.assertEqual(tuple(fig.layout.xaxis.range), (2., 4.))
        self.assertEqual(tuple(fig.layout.yaxis.range), tuple(fig.layout.yaxis2.range))
        self.assertEqual([len(trace.x) for trace in fig.data if trace.mode == "markers"], [2, 2])
        with self.assertRaises(ValueError):
            app.comparison_figure(clean, noisy, clean, 40, (4., 4.))


class ViewerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = pd.read_csv(app.ROOT / "results/results.csv")
        cls.saved_peaks = pd.read_csv(app.ROOT / "results/rpeak_pairs.csv")

    def assert_matches_benchmark(self, at, record, segment, noise, snr, method):
        self.assertFalse(at.exception, str(at.exception))
        self.assertFalse(at.error, str(at.error))
        selected = self.saved.loc[
            self.saved.record.astype(str).eq(record) & self.saved.seg_idx.eq(segment)
            & self.saved.noise_type.eq(noise) & self.saved.snr_db.eq(snr) & self.saved.method.eq(method)
        ].iloc[0]
        self.assertEqual(at.metric[0].value, app.number(selected.snr_in) + " dB")
        self.assertEqual(at.metric[1].value, app.number(selected.snr_out) + " dB")
        self.assertEqual(at.metric[2].value, app.number(selected.snr_imp) + " dB")
        table = at.dataframe[0].value
        np.testing.assert_allclose(table.iloc[1][["SNR (dB)", "RMSE (mV)", "PRD (%)", "Korelasyon"]].to_numpy(dtype=float),
                                   [selected.snr_out, selected.rmse, selected.prd, selected["corr"]], rtol=1e-7, atol=1e-7)
        peak_table = at.dataframe[1].value
        for index, source in ((0, "noisy"), (1, method)):
            expected = self.saved_peaks.loc[self.saved_peaks.pair_id.eq(selected.pair_id)
                                             & self.saved_peaks.method.eq(source)].iloc[0]
            actual = peak_table.iloc[index]
            self.assertEqual((actual.TP, actual.FP, actual.FN), (expected.tp, expected.fp, expected.fn))
            self.assertEqual(actual["Tespit sayısı"], expected.tp + expected.fp)
            np.testing.assert_allclose(actual[["Sensitivity (%)", "PPV (%)"]].to_numpy(dtype=float),
                                       [100 * expected.sensitivity, 100 * expected.ppv], equal_nan=True)

    def test_all_five_methods_and_dependent_selections_match_saved_benchmark(self):
        at = AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=60).run()
        self.assert_matches_benchmark(at, "119", 0, "ma", 6, "bandpass")
        for method in app.METHOD_NAMES:
            with self.subTest(method=method):
                at.sidebar.selectbox(key="method").select(method).run()
                self.assert_matches_benchmark(at, "119", 0, "ma", 6, method)
        at.sidebar.selectbox(key="record").select("123").run()
        at.sidebar.selectbox(key="segment").select(19).run()
        at.sidebar.selectbox(key="noise").select("em").run()
        at.sidebar.selectbox(key="snr").select(-6).run()
        self.assert_matches_benchmark(at, "123", 19, "em", -6, "dae")
        before = [m.value for m in at.metric]
        before_peak_table = at.dataframe[1].value.copy()
        at.slider(key="time_range").set_range(2., 4.).run()
        at.checkbox(key="annotations").check().run()
        self.assertFalse(at.exception, str(at.exception))
        self.assertEqual([m.value for m in at.metric], before)
        pd.testing.assert_frame_equal(at.dataframe[1].value, before_peak_table)
        at.checkbox(key="rpeak_analysis").uncheck().run()
        self.assertEqual(len(at.dataframe), 1)
        self.assertEqual([m.value for m in at.metric], before[:3])
        at.checkbox(key="rpeak_analysis").check().run()
        pd.testing.assert_frame_equal(at.dataframe[1].value, before_peak_table)
        at.sidebar.selectbox(key="split").select("train").run()
        self.assertFalse(at.exception, str(at.exception))
        self.assertEqual(set(at.sidebar.selectbox(key="record").options), {"100", "101", "103", "105", "111", "113", "117"})

    def test_real_empty_input_detection_has_undefined_ppv_and_valid_output_counts(self):
        selected = self.saved.loc[self.saved.pair_id.eq(1936) & self.saved.method.eq("dae")].iloc[0]
        at = AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=60).run()
        at.sidebar.selectbox(key="record").select(str(int(selected.record))).run()
        at.sidebar.selectbox(key="segment").select(int(selected.seg_idx)).run()
        at.sidebar.selectbox(key="snr").select(-6).run()
        at.sidebar.selectbox(key="method").select("dae").run()
        self.assert_matches_benchmark(at, "121", int(selected.seg_idx), "ma", -6, "dae")
        table = at.dataframe[1].value
        self.assertEqual(table.iloc[0]["Tespit sayısı"], 0)
        self.assertTrue(np.isnan(table.iloc[0]["PPV (%)"]))
        self.assertEqual(at.metric[5].value, "Tanımsız")
        self.assertGreater(table.iloc[1]["Tespit sayısı"], 0)

    def test_peak_failure_does_not_hide_waveform_metrics_or_show_zero_scores(self):
        with patch.object(app, "evaluate_peak_selection", side_effect=RuntimeError("detector failed")):
            at = AppTest.from_string("import app\napp.main()", default_timeout=60).run()
        self.assertFalse(at.exception, str(at.exception))
        self.assertIn("detector failed", at.error[0].value)
        self.assertEqual(len(at.metric), 3)
        self.assertEqual(len(at.dataframe), 1)
        self.assertIn("RMSE (mV)", at.dataframe[0].value.columns)

    def test_missing_dataset_is_visible_without_starting_a_pipeline(self):
        with patch.object(app, "file_signature", side_effect=FileNotFoundError("clean.npy bulunamadı")):
            at = AppTest.from_string("import app\napp.main()", default_timeout=30).run()
        self.assertFalse(at.exception, str(at.exception))
        self.assertIn("Veri yüklenemedi", at.error[0].value)
        self.assertEqual(len(at.metric), 0)

    def test_missing_dae_does_not_block_classical_methods(self):
        at = AppTest.from_string("import app\napp.main()", default_timeout=60).run()
        real_signature = app.file_signature

        def missing_model(paths):
            if app.CHECKPOINT in paths:
                raise FileNotFoundError("dae.pt bulunamadı")
            return real_signature(paths)

        with patch.object(app, "file_signature", side_effect=missing_model):
            at.sidebar.selectbox(key="method").select("dae").run()
            self.assertFalse(at.exception, str(at.exception))
            self.assertIn("dae.pt", at.error[0].value)
            at.sidebar.selectbox(key="method").select("bandpass").run()
            self.assert_matches_benchmark(at, "119", 0, "ma", 6, "bandpass")


if __name__ == "__main__":
    unittest.main()
