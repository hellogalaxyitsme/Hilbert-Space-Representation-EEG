"""Run the statistics pipeline of anchored/analyses.py on the measurements of revision_gpu.py.

anchored/analyses.py is run unchanged; only its inputs and output folders are redirected:
  * analyses.load_anchored() returns the representative-layer table of revision_gpu.py (six seeds for every
    configuration) with the same columns, annotations and full-cache column;
  * RECORDS points to a copy of results/anchored, so that results/anchored/statistics.json is left unchanged;
  * OUT points to outputs/anchored_revised[_four].
With --four-task-labels, the label-control analyses include SEED-IV.

    python anchored/revision_restats.py                     # -> results/anchored_revised/statistics.json
    python anchored/revision_restats.py --four-task-labels  # -> results/anchored_revised_four/statistics.json
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd

import analyses as A
import revision_gpu_analysis as G

_original_load = A.load_anchored


def load_revised(sleep_records: str = "sleepedf_full") -> pd.DataFrame:
    if sleep_records != "sleepedf_full":
        return _original_load(sleep_records)  # participant-disjoint evaluation of the original networks (unchanged records)
    data = G.revised(G.load_long())
    joined = pd.read_csv(A.RES / "taxonomy" / "joined_layer_checkpoint_metrics.csv")
    full = joined[joined["mode"] == "true"][["dataset", "arch", "seed", "epoch", "layer", "hsdd_odi"]]
    data = data.merge(full.rename(columns={"hsdd_odi": "fullcache_raw_odi"}), on=["dataset", "arch", "seed", "epoch", "layer"], how="left")
    data.loc[data.label_mode == "shuffled", "fullcache_raw_odi"] = np.nan
    cols = list(_original_load().columns)
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise ValueError(f"revised table lacks {missing}")
    return data[cols].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--four-task-labels", action="store_true")
    args = ap.parse_args()
    tag = "anchored_revised_four" if args.four_task_labels else "anchored_revised"
    rec = A.RES / tag
    if rec.exists():
        shutil.rmtree(rec)
    shutil.copytree(A.RES / "anchored", rec)  # read-only inputs (accuracy checks, disjoint records) travel with it
    (rec / "statistics.json").unlink()
    A.RECORDS = rec
    A.OUT = A.ROOT / "outputs" / tag
    A.load_anchored = load_revised
    if args.four_task_labels:
        A.LABELLED_TASKS = list(A.TASKS)
    A.main()
    print("wrote", rec / "statistics.json")


if __name__ == "__main__":
    main()
