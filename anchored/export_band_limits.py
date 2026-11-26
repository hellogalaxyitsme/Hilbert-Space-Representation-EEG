"""Exact band limits and Fourier-bin indices of the three partitions (supplementary table S2).

Reads the selection.json written by revision_gpu.py measure for each task (the equal-power limits computed from the
held-out measurement windows) and writes results/revision/band_limits_exact.csv with full-precision limits, the
frequency resolution and the indices of the first and last positive-frequency bin in each half-open band [lo, hi).
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import revision_gpu_analysis as G  # noqa: E402  (location of the measurement files)
CANONICAL = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
SAMPLES = {"bci2a": 751, "sleepedf_full": 3000, "seediv": 800, "p300": 200}

rows = []
for task in ("bci2a", "sleepedf_full", "seediv", "p300"):
    path = G.GPU / f"{task}_true" / "selection.json"
    if not path.exists():
        path = G.MERGED / f"{task}_true__selection.json"
    sel = json.loads(path.read_text(encoding="utf-8"))
    sfreq, n = float(sel["sfreq"]), SAMPLES[task]
    freqs = np.fft.rfftfreq(n, d=1.0 / sfreq)
    schemes = {"canonical": CANONICAL,
               "equal_power": [(float(b[1]), float(b[2])) for b in sel["equal_power_bands"]],
               "narrow_2hz": [(float(b[1]), float(b[2])) for b in sel["narrow_2hz_bands"]]}
    for scheme, bands in schemes.items():
        for k, (lo, hi) in enumerate(bands):
            idx = np.flatnonzero((freqs >= lo) & (freqs < hi))
            rows.append({"task": task, "scheme": scheme, "band": k + 1, "low_hz": repr(lo), "high_hz": repr(hi),
                         "resolution_hz": repr(sfreq / n), "first_bin": int(idx[0]), "last_bin": int(idx[-1]),
                         "n_bins": int(len(idx))})

out = ROOT / "results" / "revision" / "band_limits_exact.csv"
with out.open("w", newline="", encoding="utf-8") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(out)
for r in rows:
    if r["scheme"] == "equal_power":
        print(r)
