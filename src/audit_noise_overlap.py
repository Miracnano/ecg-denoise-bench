"""Count test windows that overlap training noise on the same NSTDB record."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit(manifest, seg_len, fs):
    """Count each test window once at each threshold, using its largest intersection."""
    starts = manifest["noise_start"]
    if (seg_len <= 0 or fs <= 0 or starts.dtype.kind not in "iu" or (starts < 0).any()
            or manifest["pair_id"].duplicated().any() or manifest["noise_type"].isna().any()
            or set(manifest["split"]) != {"train", "test"}):
        raise ValueError("Invalid window geometry, pair IDs or split labels.")
    rows = []
    for noise, group in manifest.groupby("noise_type", sort=False):
        train = group.loc[group.split == "train", "noise_start"].to_numpy(dtype=np.int64)
        test = group.loc[group.split == "test", "noise_start"]
        # Equal-length half-open intervals intersect by max(0, length - distance).
        overlap = np.array([max(0, seg_len - int(np.min(np.abs(train - start)))) if train.size else 0
                            for start in test])
        rows.append((noise, len(test), int((overlap > 0).sum()), int((overlap >= 5 * fs).sum())))
    return pd.DataFrame(rows, columns=["noise_type", "test_windows", "any_overlap", "at_least_5s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data/processed")
    directory = parser.parse_args().data
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    counts = audit(pd.read_csv(directory / "manifest.csv"), meta["seg_len"], meta["fs"])
    print(counts.to_string(index=False))
    print("Total:", counts.iloc[:, 1:].sum().to_dict())
