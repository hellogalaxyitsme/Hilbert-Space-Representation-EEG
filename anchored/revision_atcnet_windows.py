"""ATCNet window classifiers and their average.

ATCNet applies one classifier per sliding window (final_layer.0 ... final_layer.4) and averages the five window
outputs to form the logits. This script measures, at every saved checkpoint, raw and anchored ODI of each window
classifier, of the averaged logits, and of an average in which each window's response is scaled to unit norm before
averaging (the analogue of the branch normalization applied to TSception). Same windows, band masks, estimator and
precision settings as revision_gpu.py measure.

    python anchored/revision_atcnet_windows.py --task bci2a --label-mode true --project path/to/project --out path/to/atcnet_windows
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from revision_gpu import (CANONICAL, EPS, ROOT, TASK_EPOCHS, GpuCapture, TaskData, accuracy, build_model, checkpoint_dir,
                          decompose, pair_odi, report_path, write_csv)

N_WINDOWS = 5


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(EPS)


def measure(model, td: TaskData, comp: np.ndarray, device, prefix: dict, batch_windows: int = 8) -> list[dict]:
    names = tuple(f"final_layer.{w}" for w in range(N_WINDOWS)) + ("logits",)
    cap = GpuCapture(model, names)
    acc: dict[tuple, list] = {}

    def add(key, values):
        acc.setdefault(key, []).extend(np.atleast_1d(values).tolist())

    zero = np.zeros((1,) + comp.shape[2:], np.float32)
    try:
        for start in range(0, len(comp), batch_windows):
            c = comp[start:start + batch_windows]
            w = len(c)
            z_out = cap(c.reshape((-1,) + c.shape[2:]), device)
            b_out = cap(zero, device)
            zs = [z_out[f"final_layer.{i}"].double().reshape(w, 5, -1) for i in range(N_WINDOWS)]
            bs = [b_out[f"final_layer.{i}"].double().reshape(1, 1, -1) for i in range(N_WINDOWS)]
            rs = [z - b for z, b in zip(zs, bs)]
            logits = z_out["logits"].double().reshape(w, 5, -1)
            # the logits are the mean of the window outputs (Braindecode ATCNet, concat=False)
            add(("logits", "check", "max_abs_logits_minus_window_mean"), float((logits - torch.stack(zs).mean(0)).abs().max()))
            for i in range(N_WINDOWS):
                add((f"final_layer.{i}", "window", "raw_odi"), pair_odi(zs[i], False))
                add((f"final_layer.{i}", "window", "anchored_odi"), pair_odi(rs[i], True))
                add((f"final_layer.{i}", "window", "r_norm_mean"), rs[i].norm(dim=-1).mean(dim=1).cpu().numpy())
            rn = torch.stack([r.norm(dim=-1) for r in rs])  # (windows, w, bands)
            share = rn / rn.sum(0, keepdim=True).clamp_min(EPS)
            for i in range(N_WINDOWS):
                add((f"final_layer.{i}", "window", "anchored_norm_share"), share[i].mean(dim=1).cpu().numpy())
            add(("logits", "merged", "raw_odi"), pair_odi(torch.stack(zs).mean(0), False))
            add(("logits", "merged", "anchored_odi"), pair_odi(torch.stack(rs).mean(0), True))
            add(("logits", "window_normalized", "raw_odi"), pair_odi(torch.stack([unit(z) for z in zs]).mean(0), False))
            add(("logits", "window_normalized", "anchored_odi"), pair_odi(torch.stack([unit(r) for r in rs]).mean(0), True))
    finally:
        cap.close()
    rows = []
    for (layer, variant, metric), values in acc.items():
        arr = np.asarray(values, dtype=float)
        rows.append({**prefix, "layer": layer, "variant": variant, "metric": metric,
                     "value": float(np.nanmax(arr)) if metric.startswith("max_") else float(np.nanmean(arr)),
                     "n": int(np.isfinite(arr).sum())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=("bci2a", "sleepedf_full", "seediv"))
    ap.add_argument("--label-mode", default="true", choices=("true", "shuffled"))
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", default="41,42,43,44,45,46")
    ap.add_argument("--seediv-audit-cache", type=Path, default=None)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    td = TaskData(args.task, args.project, args.label_mode, args.seediv_audit_cache)
    out = args.out / f"{args.task}_{args.label_mode}"
    comp, rows, checks = None, [], []
    started = time.time()
    for seed in [int(s) for s in args.seeds.split(",")]:
        cdir = checkpoint_dir(args.project, args.task, "atcnet", args.label_mode, seed)
        report = report_path(args.project, args.task, "atcnet", args.label_mode, seed)
        recorded = {int(a["epoch"]): float(a["val_acc"]) for a in json.loads(report.read_text(encoding="utf-8"))["audits"]}
        for epoch in TASK_EPOCHS[args.task]:
            ckpt = torch.load(cdir / f"atcnet_{args.label_mode}_epoch_{epoch:03d}.pt", map_location="cpu", weights_only=False)
            cargs = ckpt.get("args", {})
            if int(cargs.get("seed", seed)) != seed:
                raise ValueError(f"seed mismatch in {cdir} epoch {epoch}")
            td.select(cargs)
            if comp is None:
                comp = decompose(td.windows, td.sfreq, CANONICAL)
            val_x, val_y, sfreq = td.val(seed, cargs)
            model, _, _ = build_model(args.task, "atcnet", val_x.shape[1], val_x.shape[2], int(len(np.unique(val_y))), sfreq)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.to(device).eval()
            acc = accuracy(model, val_x, val_y, device)
            checks.append({"seed": seed, "epoch": epoch, "recorded": recorded.get(epoch), "recomputed": acc})
            rows += measure(model, td, comp, device, {"task": args.task, "label_mode": args.label_mode, "arch": "atcnet",
                                                       "seed": seed, "epoch": epoch, "val_acc": recorded.get(epoch)})
            print(f"{args.task} seed {seed} epoch {epoch} acc {acc:.4f}/{recorded.get(epoch):.4f} {time.time() - started:.0f}s", flush=True)
            del model
    write_csv(out / "atcnet_windows.csv", rows)
    write_csv(out / "accuracy_checks.csv", checks)
    print("done", len(rows), "rows", f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
