"""Analysis of the ATCNet window-classifier measurements (revision_atcnet_windows.py).

Validates the new measurements against the canonical representative-layer measurements (logits and final_layer.4),
then compares the averaged logits with the window-normalized average and summarizes the five window classifiers.
Writes results/revision/atcnet_windows.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revision_gpu_analysis as G  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = G.GPU / "atcnet_windows"  # revision_atcnet_windows.py --out
KEY = ["dataset", "seed"]


def table(task: str, name: str) -> pd.DataFrame:
    """One output table of revision_atcnet_windows.py, from its output folder or from results/revision/measurements."""
    path = SRC / f"{task}_true" / f"{name}.csv"
    return pd.read_csv(path if path.exists() else G.MERGED / f"atcnet_windows__{task}_true__{name}.csv.gz")


frames, checks = [], []
for task in ("bci2a", "sleepedf_full", "seediv"):
    frames.append(table(task, "atcnet_windows").rename(columns={"task": "dataset"}))
    checks.append(table(task, "accuracy_checks").assign(dataset=task))
d = pd.concat(frames, ignore_index=True)
acc = pd.concat(checks, ignore_index=True)
out = {"checkpoints": int(len(acc)),
       "accuracy_max_abs_diff": float((acc.recorded - acc.recomputed).abs().max()),
       "accuracy_exact": int(((acc.recorded - acc.recomputed).abs() < 1e-9).sum()),
       "logits_minus_window_mean_max": float(d[d.metric == "max_abs_logits_minus_window_mean"].value.max())}

# cross-check with the canonical representative-layer measurements
canon = G.wide(G.load_long(), "canonical")
canon = canon[(canon.arch == "atcnet") & (canon.label_mode == "true")]
w = d.pivot_table(index=["dataset", "seed", "epoch", "layer", "variant"], columns="metric", values="value").reset_index()
for layer, variant in (("logits", "merged"), ("final_layer.4", "window")):
    m = w[(w.layer == layer) & (w.variant == variant)].merge(canon[canon.layer == layer], on=["dataset", "seed", "epoch"], suffixes=("", "_c"))
    out[f"crosscheck_{layer}"] = {"n": int(len(m)), "raw_max_abs": float((m.raw_odi - m.raw_odi_c).abs().max()),
                                  "anchored_max_abs": float((m.anchored_odi - m.anchored_odi_c).abs().max())}

final = w.groupby("dataset").epoch.transform("max")
w = w.assign(stage=np.select([w.epoch == 0, w.epoch == final], ["init", "final"], "mid"))


def endpoint(layer, variant):
    s = w[(w.layer == layer) & (w.variant == variant)].set_index(KEY)
    e = s[s.stage == "final"][["raw_odi", "anchored_odi"]] - s[s.stage == "init"][["raw_odi", "anchored_odi"]]
    e["opposite"] = np.sign(e.raw_odi) != np.sign(e.anchored_odi)
    return e


merged, normed = endpoint("logits", "merged"), endpoint("logits", "window_normalized")
lg = w[w.layer == "logits"]
out["merged_vs_normalized"] = {
    "n_trajectories": int(len(merged)),
    "mean_anchored": {v: float(lg[lg.variant == v].anchored_odi.mean()) for v in ("merged", "window_normalized")},
    "mean_raw": {v: float(lg[lg.variant == v].raw_odi.mean()) for v in ("merged", "window_normalized")},
    "max_abs_diff_anchored": float((lg[lg.variant == "merged"].set_index(["dataset", "seed", "epoch"]).anchored_odi
                                    - lg[lg.variant == "window_normalized"].set_index(["dataset", "seed", "epoch"]).anchored_odi).abs().max()),
    "opposite": {"merged": float(merged.opposite.mean()), "window_normalized": float(normed.opposite.mean())},
    "opposite_classification_agreement": float((merged.opposite == normed.opposite).mean()),
    "anchored_direction_agreement": float((np.sign(merged.anchored_odi) == np.sign(normed.anchored_odi)).mean()),
    "raw_direction_agreement": float((np.sign(merged.raw_odi) == np.sign(normed.raw_odi)).mean())}

win = w[w.variant == "window"]
shares = win.groupby("layer").anchored_norm_share.mean()
fin = win[win.stage == "final"]
out["windows"] = {
    "mean_anchored_odi": {l: float(g.anchored_odi.mean()) for l, g in win.groupby("layer")},
    "mean_raw_odi": {l: float(g.raw_odi.mean()) for l, g in win.groupby("layer")},
    "anchored_norm_share_mean": {l: float(v) for l, v in shares.items()},
    "anchored_norm_share_final_range": [float(fin.anchored_norm_share.min()), float(fin.anchored_norm_share.max())],
    "opposite": {f"final_layer.{i}": float(endpoint(f"final_layer.{i}", "window").opposite.mean()) for i in range(5)}}
signs = pd.concat({i: np.sign(endpoint(f"final_layer.{i}", "window").anchored_odi) for i in range(5)}, axis=1)
out["windows"]["anchored_direction_all_five_agree"] = float((signs.nunique(axis=1) == 1).mean())
ms = np.sign(merged.anchored_odi)
out["windows"]["anchored_direction_agree_with_merged"] = {f"final_layer.{i}": float((signs[i] == ms).mean()) for i in range(5)}
path = ROOT / "results" / "revision" / "atcnet_windows.json"
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
