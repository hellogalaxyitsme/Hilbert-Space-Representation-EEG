"""Merge the per-checkpoint measurement files into one compressed table per measurement run.

Writes results/revision/measurements/<run>.csv.gz (the rows of all shards of the run, unchanged), the ATCNet
window-classifier tables and the window selections. revision_gpu_analysis.py reads these tables when the
per-checkpoint files are not available.

    HSRG_MEASUREMENTS=path/to/measurements python anchored/export_measurements.py
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revision_gpu_analysis as G  # noqa: E402

TASKS = ("bci2a", "p300", "sleepedf_full", "seediv")
RUNS = (list(G.MEASURE_DIRS) + [f"probe_{t}" for t in TASKS] + [f"probe_{t}_shuffled" for t in TASKS]
        + ["rotation", "e60/bci2a_true", "disjoint/sleepedf_full_true", "disjoint_shuffled/sleepedf_full_shuffled"])


def main() -> None:
    G.MERGED.mkdir(parents=True, exist_ok=True)
    for run in RUNS:
        files = sorted((G.GPU / run / "shards").glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"no shards for {run} in {G.GPU}")
        frame = pd.concat([pd.read_csv(f, dtype={"label_mode": str}) for f in files], ignore_index=True)
        frame.to_csv(G.MERGED / G.merged_name(run), index=False, compression={"method": "gzip", "mtime": 0})
        print(f"{run}: {len(files)} checkpoints, {len(frame)} rows")
    for task in ("bci2a", "sleepedf_full", "seediv"):
        for name in ("atcnet_windows", "accuracy_checks"):
            frame = pd.read_csv(G.GPU / "atcnet_windows" / f"{task}_true" / f"{name}.csv")
            frame.to_csv(G.MERGED / f"atcnet_windows__{task}_true__{name}.csv.gz", index=False,
                         compression={"method": "gzip", "mtime": 0})
    for task in TASKS:
        shutil.copy(G.GPU / f"{task}_true" / "selection.json", G.MERGED / f"{task}_true__selection.json")


if __name__ == "__main__":
    main()
