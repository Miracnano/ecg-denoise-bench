"""Check that switching display language preserves an ECG selection and its results."""

import json
import unittest

from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

import app


class ViewerLanguageTests(unittest.TestCase):
    def test_language_changes_display_while_preserving_the_same_ecg(self):
        view = AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=60).run()
        for key, value in (("record", "123"), ("segment", 19), ("noise", "em"),
                           ("snr", -6), ("method", "dae")):
            view.sidebar.selectbox(key=key).select(value).run()
        view.slider(key="time_range").set_range(2., 4.).run()
        view.checkbox(key="annotations").check().run()
        self.assertFalse(view.exception)
        self.assertFalse(view.error)
        waveform_tr, peaks_tr = (item.value.copy() for item in view.dataframe)
        metrics_tr = [item.value for item in view.metric]
        plot_tr = json.loads(view.get("plotly_chart")[0].proto.spec)
        selections = {key: view.sidebar.selectbox(key=key).value for key in
                      ("split", "record", "segment", "noise", "snr", "method")}

        view.sidebar.selectbox(key="language").select("en").run()
        self.assertFalse(view.exception)
        self.assertFalse(view.error)
        self.assertEqual(view.title[0].value, "ECG denoising")
        self.assertEqual(view.metric[0].label, "Input SNR")
        self.assertEqual({key: view.sidebar.selectbox(key=key).value for key in selections}, selections)
        self.assertEqual(view.slider(key="time_range").value, (2., 4.))
        self.assertTrue(view.checkbox(key="annotations").value)
        self.assertTrue(view.checkbox(key="rpeak_analysis").value)
        waveform_en, peaks_en = (item.value for item in view.dataframe)
        assert_frame_equal(waveform_tr.drop(columns="Sinyal"),
                           waveform_en.drop(columns="Signal").rename(columns={"Correlation": "Korelasyon"}))
        assert_frame_equal(peaks_tr.drop(columns="Sinyal"),
                           peaks_en.drop(columns="Signal").rename(columns={"Detections": "Tespit sayısı"}))
        self.assertEqual([item.value for item in view.metric],
                         [value.replace(",", ".") for value in metrics_tr])
        plot_en = json.loads(view.get("plotly_chart")[0].proto.spec)
        self.assertEqual(plot_en["layout"]["xaxis2"]["title"]["text"], "Time (s)")
        self.assertEqual(plot_en["layout"]["xaxis2"]["range"], [2., 4.])
        self.assertEqual([(trace["x"], trace["y"]) for trace in plot_en["data"]],
                         [(trace["x"], trace["y"]) for trace in plot_tr["data"]])

        view.sidebar.selectbox(key="language").select("tr").run()
        self.assertFalse(view.exception)
        self.assertEqual(view.title[0].value, "ECG gürültü giderme")
        self.assertEqual([item.value for item in view.metric], metrics_tr)


if __name__ == "__main__":
    unittest.main()

