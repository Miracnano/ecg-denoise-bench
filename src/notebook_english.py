"""Localize presentation from shared routines when an English notebook calls them."""

from contextlib import contextmanager, redirect_stdout
import re
import sys
from unittest.mock import patch
import warnings

from matplotlib.figure import Figure
from matplotlib.text import Text

from src import baselines, benchmark, compare_detectors, summarize


_FIGURE_LABELS = {
    "BW · taban kayması": "BW · baseline wander",
    "MA · kas": "MA · muscle artifact",
    "EM · elektrot": "EM · electrode motion",
    "Yöntem": "Method",
    "SNR iyileşmesi (dB)": "SNR improvement (dB)",
    "Giriş SNR (dB)": "Input SNR (dB)",
    "Ortalama SNR iyileşmesi (dB)": "Mean SNR improvement (dB)",
    "Test çiftleri: yöntem ve gürültü tipine göre dağılım · tüm giriş SNR düzeyleri":
        "Test pairs by method and noise type · all input SNR levels",
    "Test çiftleri: gürültü tipi ve giriş SNR düzeyine göre ortalama iyileşme":
        "Mean SNR improvement by noise type and input SNR",
    "Ham gürültülü test ECG: R tepesi dedektörleri · tolerans ±50 ms":
        "R-peak detectors on unfiltered noisy test ECG · ±50 ms tolerance",
}


class _EnglishFigure(Figure):
    def savefig(self, *args, **kwargs):
        for label in self.findobj(Text):
            label.set_text(_FIGURE_LABELS.get(label.get_text(), label.get_text()))
        return super().savefig(*args, **kwargs)


def _translate_log(line):
    replacements = (
        (r"(\d+) test çifti tamamlandı", r"\1 test pairs completed"),
        (r"(\d+) test çifti x (\d+) yöntem", r"\1 test pairs × \2 methods"),
        (r"Özet: (\d+) koşul; her koşulda (\d+) test çifti\.",
         r"Summary: \1 conditions with \2 test pairs each."),
        (r"Ortalama SNR iyileşmesi \(dB\), yöntem x gürültü tipi; tüm SNR düzeyleri:",
         "Mean SNR improvement (dB) by method and noise type, across all input levels:"),
        (r"Kaydedildi:", "Saved:"),
        (r"Figürler:", "Figures:"),
        (r"Yeni dedektör koşusu:", "New detector run:"),
        (r"istenen seviye=(\d+), etkin seviye=(\d+)", r"requested level=\1, effective level=\2"),
    )
    for pattern, replacement in replacements:
        line = re.sub(pattern, replacement, line)
    return line


class _EnglishOutput:
    def __init__(self, stream):
        self.stream = stream

    def write(self, message):
        self.stream.write(_translate_log(message))
        return len(message)

    def flush(self):
        self.stream.flush()


@contextmanager
def english_messages():
    """Translate progress and wavelet warnings within a notebook operation."""
    show_warning = warnings.showwarning
    shown_levels = set()

    def show_english_warning(message, category, filename, lineno, file=None, line=None):
        original = str(message)
        translated = _translate_log(original)
        if translated != original:
            if translated not in shown_levels:
                shown_levels.add(translated)
                show_warning(translated, category, filename, lineno, file, "")
        else:
            show_warning(message, category, filename, lineno, file, line)

    with (redirect_stdout(_EnglishOutput(sys.stdout)),
          patch.object(warnings, "showwarning", show_english_warning)):
        yield


def denoise_wavelet(*args, **kwargs):
    """Use the common wavelet method with an English level warning."""
    with english_messages():
        return baselines.denoise_wavelet(*args, **kwargs)


def run_benchmark(*args, **kwargs):
    """Call the common benchmark and label its exported figures in English."""
    with english_messages(), patch.object(summarize, "Figure", _EnglishFigure):
        return benchmark.run_benchmark(*args, **kwargs)


def run_detector_comparison(*args, **kwargs):
    """Call the common detector comparison and label its figure in English."""
    with english_messages(), patch.object(compare_detectors, "Figure", _EnglishFigure):
        return compare_detectors.run_detector_comparison(*args, **kwargs)


def evaluate_pairs(*args, **kwargs):
    """Use the shared metrics with English notebook progress messages."""
    with english_messages():
        return benchmark.evaluate_pairs(*args, **kwargs)

