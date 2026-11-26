"""Does the same seed give the same initialization across tasks?

For each architecture and seed, loads the epoch-0 checkpoint of every task and compares parameters that have the same
name and shape in two tasks (shapes differ where they depend on channels, samples or classes).

    python anchored/revision_init_check.py path/to/project > init_check.json
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revision_gpu as R  # noqa: E402

P = Path(sys.argv[1])  # project folder with reports/ and the saved checkpoints
TASKS = ["bci2a", "p300", "sleepedf_full", "seediv"]
out = []
for arch in ["eegnet", "shallowconvnet", "eegconformer", "tsception", "atcnet"]:
    for seed in range(41, 47):
        states = {}
        for t in TASKS:
            if t == "p300" and arch == "atcnet":
                continue
            p = R.checkpoint_dir(P, t, arch, "true", seed) / f"{arch}_true_epoch_000.pt"
            if p.exists():
                states[t] = torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"]
        for a, b in itertools.combinations(sorted(states), 2):
            sa, sb = states[a], states[b]
            same = [k for k in sa if k in sb and sa[k].shape == sb[k].shape and sa[k].dtype.is_floating_point and sa[k].numel() > 1]
            weights = [k for k in same if not (torch.all(sa[k] == sa[k].flatten()[0]) and torch.all(sb[k] == sb[k].flatten()[0]))]
            ident = [k for k in weights if torch.equal(sa[k], sb[k])]
            corr = [float(np.corrcoef(sa[k].flatten().numpy(), sb[k].flatten().numpy())[0, 1]) for k in weights if k not in ident]
            n_params = sum(v.numel() for k, v in sa.items() if v.dtype.is_floating_point)
            out.append({"arch": arch, "seed": seed, "tasks": f"{a}-{b}", "random_tensors_same_shape": len(weights),
                        "identical_tensors": len(ident), "identical_numel": int(sum(sa[k].numel() for k in ident)),
                        "numel_task_a": int(n_params), "max_abs_corr_nonidentical": float(np.nanmax(np.abs(corr))) if corr else None,
                        "identical_names": ident[:6]})
summary = {"pairs": len(out), "pairs_with_identical_tensors": sum(r["identical_tensors"] > 0 for r in out),
           "by_arch": {a: {"pairs": sum(r["arch"] == a for r in out),
                           "with_identical": sum(r["arch"] == a and r["identical_tensors"] > 0 for r in out),
                           "max_identical_fraction": max((r["identical_numel"] / r["numel_task_a"] for r in out if r["arch"] == a), default=0)}
                       for a in ["eegnet", "shallowconvnet", "eegconformer", "tsception", "atcnet"]}}
print(json.dumps({"summary": summary, "rows": out}, indent=1))
