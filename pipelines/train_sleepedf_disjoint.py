#!/usr/bin/env python3
"""Sleep-EDF retraining with a participant-disjoint training set.

Identical to train_sleepedf_arch_dynamics.py except that every training recording whose participant also has a
held-out recording is removed from the training pool. The held-out set (last `val_recordings` recordings, class-balanced
with the run seed) is unchanged, so held-out accuracy and the fixed geometry windows are directly comparable with the
networks trained by train_sleepedf_arch_dynamics.py. The dropped recordings are written to the output JSON under "disjoint".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "pipelines"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_sleepedf_arch_dynamics as T  # noqa: E402
import train_sleepedf_arch_layer_audit as L  # noqa: E402
from hsdd.io import write_json  # noqa: E402

DROPPED: dict = {}


def participant(recording: str) -> str:
    return recording[:5]  # e.g. SC463 for SC4631E0-PSG.edf (same rule as run_anchored_heldout.participant)


def load_cache_disjoint(path: Path, val_recordings: int, seed: int, max_train_per_class: int, max_val_per_class: int):
    data = L.load_cache(path, val_recordings, seed, max_train_per_class, max_val_per_class)  # recording-level split
    x, y, rid = data["x"], data["y"], data["recording_id"]
    names = data["recording_names"]
    unique = sorted(set(rid.tolist()))
    val_ids = set(unique[-val_recordings:])
    val_participants = {participant(names[i]) for i in val_ids}
    drop = sorted(i for i in unique if i not in val_ids and participant(names[i]) in val_participants)
    train_idx_all = np.flatnonzero(~np.isin(rid, sorted(val_ids)) & ~np.isin(rid, drop))
    train_idx = train_idx_all[L.balanced_indices(y[train_idx_all], max_train_per_class, seed)]
    shared = {participant(names[i]) for i in set(rid[train_idx].tolist())} & val_participants
    assert not shared, f"participants still shared: {shared}"
    DROPPED.update({"dropped_training_recordings": [names[i] for i in drop],
                    "shared_participants_removed": sorted({participant(names[i]) for i in drop}),
                    "n_train_windows_recording_split_pool": int((~np.isin(rid, sorted(val_ids))).sum()),
                    "n_train_windows_disjoint_pool": int(len(train_idx_all)),
                    "val_windows_identical_to_recording_split": True})
    print("disjoint training pool:", DROPPED, flush=True)
    data["train_x"], data["train_y"] = x[train_idx], y[train_idx]
    data["train_recordings"] = [names[i] for i in unique if i not in val_ids and i not in drop]
    return data


def main() -> None:
    T.load_cache = load_cache_disjoint  # the training script resolves load_cache from its own module namespace
    T.main()
    out = Path(T.parse_args().out)
    payload = __import__("json").loads(out.read_text(encoding="utf-8"))
    payload["disjoint"] = DROPPED
    write_json(out, payload)


if __name__ == "__main__":
    main()
