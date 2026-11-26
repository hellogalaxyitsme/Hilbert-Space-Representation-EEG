"""Additional statistics computed from the representative-layer and all-layer measurements.

No network is evaluated here. Every quantity is derived from the records already
read by ``anchored/analyses.py``; definitions (coupling, endpoint change, rules,
bootstrap clusters) are imported from that module so that they cannot drift.

    python anchored/revision_offline.py            # full run, 5,000 draws
    python anchored/revision_offline.py --validate # check fast bootstrap against analyses.py

Outputs: results/revision/offline.json and outputs/revision/*.csv
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import analyses as A

OUT_JSON = A.RES / "revision"
OUT_CSV = A.ROOT / "outputs" / "revision"
# training reports (per-epoch history and checkpoint audits) written by the training pipelines; not distributed
REPORTS = Path(os.environ.get("HSRG_REPORTS", A.ROOT.parents[1] / "reports"))
INV_PI = 1.0 / np.pi


# ---------------------------------------------------------------------------
# Fast cluster bootstrap that reproduces the draw sequence of analyses.py
# ---------------------------------------------------------------------------

class ClusterSampler:
    """Row multiplicities for cluster-bootstrap draws.

    Clusters and their order follow ``analyses.run_bootstrap`` and
    ``analyses.summarize_transfer``: tasks in sorted order, clusters
    (dataset, arch, seed) in sorted order within each task, and one
    ``rng.integers(0, n, n)`` call per task per draw from
    ``default_rng(RNG_SEED)``. A statistic evaluated on the weighted rows equals
    the statistic of the concatenated resample used by analyses.py.
    """

    def __init__(self, frame: pd.DataFrame, cluster=("dataset", "arch", "seed"), within_task: bool = True):
        frame = frame.reset_index(drop=True)
        cluster = list(cluster)
        if within_task and "dataset" in cluster and frame["dataset"].nunique() > 1:
            parts = [part for _, part in frame.groupby("dataset")]
        else:
            parts = [frame]
        self.n_rows = len(frame)
        self.task_clusters = []  # list per task of arrays of row-index arrays
        for part in parts:
            groups = [g.index.to_numpy() for _, g in part.groupby(cluster)]
            self.task_clusters.append(groups)

    def draws(self, n_draws: int = A.DRAWS, seed: int = A.RNG_SEED):
        rng = np.random.default_rng(seed)
        for _ in range(n_draws):
            w = np.zeros(self.n_rows)
            for groups in self.task_clusters:
                picks = rng.integers(0, len(groups), len(groups))
                counts = np.bincount(picks, minlength=len(groups))
                for g, c in zip(groups, counts):
                    if c:
                        w[g] += c
            yield w


def interval(est, values):
    values = np.asarray(values, dtype=float)
    return [float(est), float(np.nanquantile(values, 0.025)), float(np.nanquantile(values, 0.975))]


def boot(frame: pd.DataFrame, stat_w, cluster=("dataset", "arch", "seed"), within_task: bool = True):
    """Percentile interval for a statistic written in weighted form ``stat_w(frame, w)``."""
    frame = frame.reset_index(drop=True)
    sampler = ClusterSampler(frame, cluster, within_task)
    est = stat_w(frame, np.ones(len(frame)))
    vals = [stat_w(frame, w) for w in sampler.draws()]
    return interval(est, vals)


def wmean(x, w):
    x = np.asarray(x, dtype=float)
    return float(np.sum(x * w) / np.sum(w)) if np.sum(w) > 0 else np.nan


# ---------------------------------------------------------------------------
# Leave-one-task-out sign prediction in weighted form
# ---------------------------------------------------------------------------

class SignRules:
    """Weighted re-implementation of ``analyses.transfer`` with extra scores.

    ``rule`` selects the grouping used by the architecture-specific rule:
    "group" = (architecture, operation group) as in the manuscript,
    "arch" = architecture only. Rows whose group has no prediction are dropped
    for every rule, as in analyses.transfer, so all rules are scored on the same rows.
    """

    def __init__(self, coup: pd.DataFrame, col: str, tasks: list[str]):
        c = coup[coup.dataset.isin(tasks)].reset_index(drop=True)
        self.frame = c
        self.tasks = sorted(tasks)
        self.task = c.dataset.map({t: i for i, t in enumerate(self.tasks)}).to_numpy()
        self.val = c[col].to_numpy(float)
        self.sign = np.sign(self.val)
        self.pos = (self.val > 0).astype(float)
        self.keys = {
            "group": pd.factorize(c.arch.astype(str) + "|" + c.operation_group.astype(str))[0],
            "arch": pd.factorize(c.arch.astype(str))[0],
        }

    def _predict(self, key, w, held):
        train = self.task != held
        k, wt = key[train], w[train]
        sums = np.bincount(k, weights=wt * self.val[train], minlength=key.max() + 1)
        size = np.bincount(k, weights=wt, minlength=key.max() + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = sums / size
        valid = (size >= 3) & (np.abs(np.nan_to_num(mean)) > 1e-12)
        return np.where(valid, np.sign(mean), np.nan)

    def score(self, w, rule="group", scored_by="group"):
        """Per-task and task-averaged accuracy, balanced accuracy and kappa.

        ``scored_by`` fixes which rule's coverage defines the scored rows, so
        that different rules are compared on identical rows.
        """
        out = {"acc": [], "bal": [], "kappa": [], "prior_pos": [], "maj_acc": [], "n": []}
        for h in range(len(self.tasks)):
            test = self.task == h
            cover = self._predict(self.keys[scored_by], w, h)[self.keys[scored_by][test]]
            pred = self._predict(self.keys[rule], w, h)[self.keys[rule][test]]
            ok = ~np.isnan(cover) & ~np.isnan(pred)
            train = self.task != h
            majority = 1.0 if wmean(self.pos[train], w[train]) >= 0.5 else -1.0
            tw, ts, tp = w[test][ok], self.sign[test][ok], pred[ok]
            if tw.sum() == 0:
                for v in out.values():
                    v.append(np.nan)
                continue
            acc = wmean(ts == tp, tw)
            pos, neg = ts > 0, ts < 0
            rec_pos = wmean((tp == 1)[pos], tw[pos]) if tw[pos].sum() > 0 else np.nan
            rec_neg = wmean((tp == -1)[neg], tw[neg]) if tw[neg].sum() > 0 else np.nan
            p_true_pos = wmean(pos, tw)
            p_pred_pos = wmean(tp == 1, tw)
            pe = p_true_pos * p_pred_pos + (1 - p_true_pos) * (1 - p_pred_pos)
            out["acc"].append(acc)
            out["bal"].append(np.nanmean([rec_pos, rec_neg]))
            out["kappa"].append((acc - pe) / (1 - pe) if pe < 1 else np.nan)
            out["prior_pos"].append(p_true_pos)
            out["maj_acc"].append(wmean(ts == majority, tw))
            out["n"].append(float(tw.sum()))
        return {k: np.asarray(v, float) for k, v in out.items()}


def sign_rule_summary(coup: pd.DataFrame, col: str, tasks: list[str], n_draws: int = A.DRAWS) -> dict:
    """Group rule, architecture-only rule and majority rule with refitted intervals."""
    rules = SignRules(coup, col, tasks)
    sampler = ClusterSampler(rules.frame)
    ones = np.ones(len(rules.frame))
    point = {r: rules.score(ones, r) for r in ("group", "arch")}

    def summary(sc):
        return {"acc": float(np.mean(sc["acc"])), "bal": float(np.mean(sc["bal"])), "kappa": float(np.mean(sc["kappa"])),
                "maj_acc": float(np.mean(sc["maj_acc"]))}

    names = ("group_acc", "arch_acc", "maj_acc", "group_bal", "arch_bal", "group_kappa", "arch_kappa",
             "group_minus_maj", "arch_minus_maj", "group_minus_arch", "group_minus_arch_bal", "group_minus_arch_kappa")
    draws = {k: [] for k in names}
    for w in sampler.draws(n_draws):
        g, a = summary(rules.score(w, "group")), summary(rules.score(w, "arch"))
        vals = (g["acc"], a["acc"], g["maj_acc"], g["bal"], a["bal"], g["kappa"], a["kappa"],
                g["acc"] - g["maj_acc"], a["acc"] - g["maj_acc"], g["acc"] - a["acc"], g["bal"] - a["bal"], g["kappa"] - a["kappa"])
        for k, v in zip(names, vals):
            draws[k].append(v)
    g, a = summary(point["group"]), summary(point["arch"])
    est = dict(zip(names, (g["acc"], a["acc"], g["maj_acc"], g["bal"], a["bal"], g["kappa"], a["kappa"],
                           g["acc"] - g["maj_acc"], a["acc"] - g["maj_acc"], g["acc"] - a["acc"], g["bal"] - a["bal"],
                           g["kappa"] - a["kappa"])))
    res = {k: interval(est[k], draws[k]) for k in names}
    res["majority_balanced_accuracy"] = 0.5
    res["majority_kappa"] = 0.0
    res["n"] = int(np.nansum(point["group"]["n"]))
    res["by_task"] = {
        t: {"n": int(point["group"]["n"][i]), "prior_positive": float(point["group"]["prior_pos"][i]),
            "group_acc": float(point["group"]["acc"][i]), "group_bal": float(point["group"]["bal"][i]),
            "group_kappa": float(point["group"]["kappa"][i]), "arch_acc": float(point["arch"]["acc"][i]),
            "arch_bal": float(point["arch"]["bal"][i]), "arch_kappa": float(point["arch"]["kappa"][i]),
            "majority_acc": float(point["group"]["maj_acc"][i])}
        for i, t in enumerate(rules.tasks)}
    return res


# ---------------------------------------------------------------------------
# Validation against analyses.py
# ---------------------------------------------------------------------------

def validate(data: pd.DataFrame, n_draws: int) -> dict:
    """Fast implementations must reproduce analyses.py exactly (point and interval)."""
    report = {}
    delta = A.endpoint_changes(data)
    dt = delta[delta.label_mode == "true"].reset_index(drop=True)
    fast = boot(dt, lambda f, w: wmean(f.opposite, w))
    report["opposite_fast"] = fast
    rng_ref = A.run_bootstrap(dt, lambda f: f.opposite.mean()) if n_draws == A.DRAWS else None
    report["opposite_reference"] = rng_ref

    coup = A.coupling(data)
    for col in ("r_raw", "r_anch"):
        ref = A.transfer(coup, col, A.TASKS)
        rules = SignRules(coup, col, A.TASKS)
        sc = rules.score(np.ones(len(rules.frame)))
        ref_task = ref.groupby("dataset")[["tax_correct", "maj_correct"]].mean()
        report[f"transfer_{col}"] = {
            "fast_tax": sc["acc"].tolist(), "ref_tax": ref_task.tax_correct.reindex(rules.tasks).tolist(),
            "fast_maj": sc["maj_acc"].tolist(), "ref_maj": ref_task.maj_correct.reindex(rules.tasks).tolist(),
            "fast_n": sc["n"].tolist(), "ref_n": ref.groupby("dataset").size().reindex(rules.tasks).tolist()}
    return report


# ---------------------------------------------------------------------------
# Training records (learning curves, shuffled-label fit)
# ---------------------------------------------------------------------------

def report_path(task: str, arch: str, mode: str, seed: int) -> Path:
    if task == "bci2a":
        suffix = "" if seed == 41 else f"_seed{seed}"
        return REPORTS / f"{arch}_bci2a_dynamics_{mode}{suffix}.json"
    return REPORTS / f"{task}_{arch}_dynamics_{mode}_seed{seed}.json"


def training_records() -> tuple[pd.DataFrame, pd.DataFrame, list]:
    hist, audits, missing = [], [], []
    for task in A.TASKS:
        for arch in A.ARCH_ORDER:
            for mode in ("true", "shuffled"):
                for seed in range(41, 47):
                    path = report_path(task, arch, mode, seed)
                    if not path.exists():
                        missing.append(str(path.name))
                        continue
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    run_seed = payload.get("run", {}).get("seed", seed)
                    if int(run_seed) != seed:
                        raise ValueError(f"{path} records seed {run_seed}")
                    for row in payload["history"]:
                        hist.append({"dataset": task, "arch": arch, "label_mode": mode, "seed": seed, **row})
                    for a in payload["audits"]:
                        audits.append({"dataset": task, "arch": arch, "label_mode": mode, "seed": seed,
                                       **{k: a[k] for k in ("epoch", "train_acc", "train_loss", "val_acc", "val_loss")}})
    return pd.DataFrame(hist), pd.DataFrame(audits), missing


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def band_bins() -> pd.DataFrame:
    """Number of rFFT bins inside each canonical band (mask low <= f < high, as in fft_band_components)."""
    shapes = {"bci2a": (751, 250.0), "sleepedf_full": (3000, 100.0), "seediv": (800, 200.0), "p300": (200, 200.0)}
    bands = (("delta", 1, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30), ("gamma", 30, 45))
    rows = []
    for task, (n, fs) in shapes.items():
        f = np.fft.rfftfreq(n, d=1.0 / fs)
        row = {"dataset": task, "n_times": n, "sfreq": fs, "resolution_hz": fs / n}
        for name, lo, hi in bands:
            row[name] = int(((f >= lo) & (f < hi)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def per_task_fraction(coup: pd.DataFrame, col: str) -> dict:
    out = {"pooled": boot(coup, lambda f, w: wmean(f[col] > 0, w))}
    for d, g in coup.groupby("dataset"):
        out[d] = boot(g, lambda f, w: wmean(f[col] > 0, w))
        out[d].append(int(len(g)))
    out["task_weighted"] = float(coup.groupby("dataset")[col].apply(lambda s: (s > 0).mean()).mean())
    return out


def coupling_summary(data: pd.DataFrame, label: str) -> tuple[dict, pd.DataFrame]:
    coup = A.coupling(data)
    res = {"n": int(len(coup)),
           "raw_positive": per_task_fraction(coup, "r_raw"),
           "anchored_positive": per_task_fraction(coup, "r_anch"),
           "sign_agreement": boot(coup, lambda f, w: wmean(f.agree, w)),
           "mean_r_by_task_arch": {f"{d}/{a}": {"raw": float(g.r_raw.mean()), "anchored": float(g.r_anch.mean()), "n": int(len(g))}
                                   for (d, a), g in coup.groupby(["dataset", "arch"])}}
    coup.to_csv(OUT_CSV / f"coupling_{label}.csv", index=False)
    return res, coup


def fixed_epoch_association(data: pd.DataFrame) -> dict:
    """Association between ODI and accuracy across seeds at a matched training epoch.

    Training time is removed by centring ODI and accuracy within each
    (task, architecture, epoch) cell [network level] or (task, architecture, layer,
    epoch) cell [layer level]; the remaining variation is across seeds only.
    """
    true = data[(data.label_mode == "true") & (data.epoch > 0)]
    res = {}
    net = true.groupby(["dataset", "arch", "seed", "epoch", "final_epoch"])[["raw_odi", "anchored_odi", "val_acc"]].mean().reset_index()
    for unit, frame, cell in (("network", net, ["dataset", "arch", "epoch"]),
                              ("layer", true, ["dataset", "arch", "layer", "epoch"])):
        f = frame.copy()
        for c in ("raw_odi", "anchored_odi", "val_acc"):
            f[c + "_c"] = f[c] - f.groupby(cell)[c].transform("mean")
        f = f[f.groupby(cell).seed.transform("nunique") >= 4].reset_index(drop=True)

        def corr_w(fr, w, col):
            x, y = fr[col + "_c"].to_numpy(), fr["val_acc_c"].to_numpy()
            mx, my = np.sum(w * x) / w.sum(), np.sum(w * y) / w.sum()
            cov = np.sum(w * (x - mx) * (y - my))
            return float(cov / np.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (y - my) ** 2)))

        for scope, sub in (("all_epochs", f), ("final_epoch", f[f.epoch == f.final_epoch])):
            sub = sub.reset_index(drop=True)
            entry = {"n": int(len(sub)), "cells": int(sub.groupby(cell).ngroups)}
            for col in ("raw_odi", "anchored_odi"):
                entry[col] = boot(sub, lambda fr, w, col=col: corr_w(fr, w, col))
            entry["by_arch"] = {a: {col: float(stats.pearsonr(g[col + "_c"], g["val_acc_c"])[0]) for col in ("raw_odi", "anchored_odi")}
                                for a, g in sub.groupby("arch") if len(g) > 3}
            res[f"{unit}/{scope}"] = entry
    return res


def label_effect_sizes(data: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Seed-matched true-minus-shuffled differences at the end of training, with dispersion."""
    lab = data[data.dataset.isin(A.LABELLED_TASKS)]
    both = lab.groupby(A.KEY + ["epoch"]).label_mode.transform("nunique") == 2
    lab = lab[both]
    per = lab.groupby(["dataset", "label_mode", "arch", "seed", "epoch", "final_epoch"])[["raw_odi", "anchored_odi", "val_acc"]].mean().reset_index()
    per = per[per.epoch == per.final_epoch]
    rows = []
    for (d, a), g in per.groupby(["dataset", "arch"]):
        wide = g.pivot(index="seed", columns="label_mode", values=["raw_odi", "anchored_odi", "val_acc"]).dropna()
        for metric in ("anchored_odi", "raw_odi", "val_acc"):
            diff = (wide[(metric, "true")] - wide[(metric, "shuffled")]).to_numpy()
            n, m, sd = len(diff), diff.mean(), diff.std(ddof=1)
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
            rows.append({"dataset": d, "arch": a, "metric": metric, "n_pairs": n, "true_mean": wide[(metric, "true")].mean(),
                         "shuffled_mean": wide[(metric, "shuffled")].mean(), "diff_mean": m, "diff_sd": sd,
                         "ci_low": m - half, "ci_high": m + half, "d_z": m / sd if sd > 0 else np.nan,
                         "n_positive": int((diff > 0).sum()),
                         "true_sd_between_seeds": wide[(metric, "true")].std(ddof=1),
                         "shuffled_sd_between_seeds": wide[(metric, "shuffled")].std(ddof=1)})
    tab = pd.DataFrame(rows)
    anch = tab[tab.metric == "anchored_odi"]
    res = {"task_architecture_means": {"n": int(len(anch)), "abs_median": float(anch.diff_mean.abs().median()),
                                       "abs_max": float(anch.diff_mean.abs().max())},
           "anchored_dz_range": [float(anch.d_z.min()), float(anch.d_z.max())],
           "anchored_abs_dz_median": float(anch.d_z.abs().median()),
           "ci_excluding_zero": int(((anch.ci_low > 0) | (anch.ci_high < 0)).sum())}
    return res, tab


def opposite_relative(dt: pd.DataFrame, start: pd.DataFrame) -> list:
    """Opposite directions when both changes exceed a fraction of their initial value."""
    f = dt.merge(start, on=["label_mode"] + A.KEY, suffixes=("", "_init"))
    f["rel_raw"] = f.raw_odi.abs() / f.raw_odi_init
    f["rel_anch"] = f.anchored_odi.abs() / f.anchored_odi_init
    rows = []
    for tau in (0.0, 0.01, 0.05, 0.10, 0.20):
        keep = f[(f.rel_raw > tau) & (f.rel_anch > tau)].reset_index(drop=True)
        est = boot(keep, lambda fr, w: wmean(fr.opposite, w))
        rows.append({"relative_threshold": tau, "n": int(len(keep)), "opposite": est[0], "ci_low": est[1], "ci_high": est[2],
                     **{f"opposite_{a}": float(g.opposite.mean()) for a, g in keep.groupby("arch")},
                     **{f"n_{a}": int(len(g)) for a, g in keep.groupby("arch")}})
    return rows


def duplicate_trajectories(all_layers: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Layers whose raw-ODI trajectory is identical to another layer of the same network."""
    piv = all_layers.pivot_table(index=["dataset", "arch", "seed", "layer"], columns="epoch", values="raw_odi")
    dup_sets = {}
    keep_rows = []
    for (d, a, s), g in piv.groupby(level=[0, 1, 2]):
        g = g.droplevel([0, 1, 2]).dropna(axis=1, how="all")
        names = list(g.index)
        seen: list[list[str]] = []
        for n in names:
            for cluster in seen:
                if np.allclose(g.loc[n].to_numpy(), g.loc[cluster[0]].to_numpy(), atol=1e-12, rtol=0, equal_nan=True):
                    cluster.append(n)
                    break
            else:
                seen.append([n])
        for cluster in seen:
            keep = "logits" if "logits" in cluster else sorted(cluster)[0]
            keep_rows.append((d, a, s, keep))
            if len(cluster) > 1:
                dup_sets.setdefault((a, tuple(sorted(cluster))), set()).add((d, s))
    summary = [{"arch": a, "layers": list(c), "networks": len(v)} for (a, c), v in sorted(dup_sets.items())]
    keep = pd.DataFrame(keep_rows, columns=["dataset", "arch", "seed", "layer"])
    return keep, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--draws", type=int, default=A.DRAWS)
    args = parser.parse_args()
    OUT_JSON.mkdir(parents=True, exist_ok=True)
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    data = A.load_anchored()

    if args.validate:
        rep = validate(data, args.draws)
        print(json.dumps(rep, indent=1, default=float))
        return

    s: dict[str, object] = {}
    true = data[data.label_mode == "true"]

    # Units of analysis and seed coverage.
    delta = A.endpoint_changes(data)
    dt = delta[delta.label_mode == "true"].reset_index(drop=True)
    coup = A.coupling(data)
    s["counts"] = {
        "representative_layers_by_task": {d: int(g.groupby(["arch", "layer"]).ngroups) for d, g in true.groupby("dataset")},
        "coupling_trajectories": int(len(coup)), "endpoint_trajectories": int(len(dt)),
        "coupling_not_endpoint": sorted({f"{r.dataset}/{r.arch}/{r.seed}" for r in coup.merge(dt[A.KEY], how="left", on=A.KEY, indicator=True).query("_merge == 'left_only'").itertuples()}),
        "epochs_per_trajectory": {f"{k[0]}/{k[1]}/{k[2]}": int(v) for k, v in true.groupby(["dataset", "arch", "seed"]).epoch.nunique().items()
                                  if v < true[true.dataset == k[0]].epoch.nunique()},
    }

    # Coupling with and without initialization, per task.
    s["coupling_with_init"], _ = coupling_summary(data, "with_init")
    s["coupling_without_init"], coup_noinit = coupling_summary(data[data.epoch > 0], "without_init")
    # Endpoint disagreement measured from training epoch 1 instead of initialization.
    d1 = data[data.epoch > 0].copy()
    start1 = d1[d1.epoch == d1.groupby("dataset").epoch.transform(lambda e: sorted(e.unique())[0])]
    k = ["label_mode"] + A.KEY
    end = d1[d1.epoch == d1.final_epoch].set_index(k)[["raw_odi", "anchored_odi"]]
    chg = (end - start1.set_index(k)[["raw_odi", "anchored_odi"]]).dropna()
    chg["opposite"] = np.sign(chg.raw_odi) != np.sign(chg.anchored_odi)
    chg = chg.reset_index()
    ct = chg[chg.label_mode == "true"].reset_index(drop=True)
    s["opposite_from_epoch1"] = {"pooled": boot(ct, lambda f, w: wmean(f.opposite, w)), "n": int(len(ct)),
                                 "by_task": {d: float(g.opposite.mean()) for d, g in ct.groupby("dataset")},
                                 "by_arch": {a: float(g.opposite.mean()) for a, g in ct.groupby("arch")}}

    # Matched-epoch association across seeds.
    s["fixed_epoch_association"] = fixed_epoch_association(data)

    # Balanced accuracy, kappa, sign prior, architecture-only rule.
    rules = {}
    three = [t for t in A.TASKS if t != "sleepedf_full"]
    for label, frame in (("with_init", coup), ("without_init", coup_noinit)):
        for col, name in (("r_raw", "raw"), ("r_anch", "anchored")):
            rules[f"{label}/{name}/four"] = sign_rule_summary(frame, col, A.TASKS, args.draws)
            rules[f"{label}/{name}/three"] = sign_rule_summary(frame, col, three, args.draws)
    all_layers = A.all_layer_table()
    coup_all = A.coupling(all_layers, cols=(("raw_odi", "r_raw"),))
    rules["with_init/raw_all_layers/four"] = sign_rule_summary(coup_all, "r_raw", A.TASKS, args.draws)
    keep, dup_summary = duplicate_trajectories(all_layers)
    coup_dedup = coup_all.merge(keep, on=["dataset", "arch", "seed", "layer"])
    rules["with_init/raw_all_layers_dedup/four"] = sign_rule_summary(coup_dedup, "r_raw", A.TASKS, args.draws)
    coup_all_noinit = A.coupling(all_layers[all_layers.epoch > 0], cols=(("raw_odi", "r_raw"),))
    rules["without_init/raw_all_layers/four"] = sign_rule_summary(coup_all_noinit, "r_raw", A.TASKS, args.draws)
    s["sign_rules"] = rules
    s["duplicate_trajectories"] = {"sets": dup_summary, "trajectories_before": int(len(coup_all)), "after": int(len(coup_dedup))}

    # Relative thresholds.
    start = data[data.epoch == 0][["label_mode"] + A.KEY + ["raw_odi", "anchored_odi"]]
    s["opposite_relative_threshold"] = opposite_relative(dt, start)

    # Bootstrap that resamples (architecture, seed) jointly across tasks.
    s["opposite_cross_task_cluster"] = boot(dt, lambda f, w: wmean(f.opposite, w), cluster=("arch", "seed"), within_task=False)
    s["coupling_agreement_cross_task_cluster"] = boot(coup, lambda f, w: wmean(f.agree, w), cluster=("arch", "seed"), within_task=False)

    # Label-control effect sizes.
    s["label_effects"], effects = label_effect_sizes(data)
    effects.to_csv(OUT_CSV / "label_effect_sizes.csv", index=False)
    patch = data[(data.arch == "eegconformer") & (data.layer == "patch_embedding") & data.dataset.isin(A.LABELLED_TASKS)]
    ex = []
    for (d, m, sd), g in patch.groupby(["dataset", "label_mode", "seed"]):
        g = g.sort_values("epoch")
        if g.epoch.iloc[0] == 0 and g.epoch.iloc[-1] == g.final_epoch.iloc[0]:
            ex.append({"dataset": d, "label_mode": m, "seed": sd,
                       "raw_change": g.raw_odi.iloc[-1] - g.raw_odi.iloc[0], "anchored_change": g.anchored_odi.iloc[-1] - g.anchored_odi.iloc[0],
                       "val_acc_end": g.val_acc.iloc[-1]})
    ex = pd.DataFrame(ex)
    ex.to_csv(OUT_CSV / "worked_example_conformer_patch.csv", index=False)
    s["worked_example"] = {f"{d}/{m}": {c: [float(g[c].mean()), float(g[c].std(ddof=1))] for c in ("raw_change", "anchored_change", "val_acc_end")}
                           for (d, m), g in ex.groupby(["dataset", "label_mode"])}

    # Training records.
    hist, aud, missing = training_records()
    hist.to_csv(OUT_CSV / "learning_curves_history.csv", index=False)
    aud.to_csv(OUT_CSV / "learning_curves_checkpoints.csv", index=False)
    last = aud[aud.epoch == aud.groupby("dataset").epoch.transform("max")]
    fit = last.groupby(["dataset", "arch", "label_mode"]).agg(train_acc=("train_acc", "mean"), train_acc_sd=("train_acc", "std"),
                                                             val_acc=("val_acc", "mean"), val_acc_sd=("val_acc", "std"),
                                                             n=("seed", "nunique")).reset_index()
    fit.to_csv(OUT_CSV / "final_training_fit.csv", index=False)
    best = hist.loc[hist.groupby(["dataset", "arch", "label_mode", "seed"]).val_acc.idxmax()]
    s["training_records"] = {"missing_reports": missing, "runs": int(hist.groupby(["dataset", "arch", "label_mode", "seed"]).ngroups),
                             "best_epoch_true": {f"{d}/{a}": [float(g.epoch.mean()), int(g.epoch.min()), int(g.epoch.max())]
                                                 for (d, a), g in best[best.label_mode == "true"].groupby(["dataset", "arch"])}}

    # Baseline by layer and task; references by layer.
    bl = true.groupby(["dataset", "arch", "layer"]).agg(baseline_median=("baseline", "median"), anchored=("anchored_odi", "mean"),
                                                        raw=("raw_odi", "mean"), alpha_d=("alpha_d", "mean"), dim=("output_dim", "first"))
    bl.to_csv(OUT_CSV / "baseline_by_task_layer.csv")
    ref = true.groupby(["arch", "layer"]).agg(anchored=("anchored_odi", "mean"), alpha_d=("alpha_d", "mean"),
                                              baseline_median=("baseline", "median"))
    init_end = true[(true.epoch == 0) | (true.epoch == true.final_epoch)].assign(point=lambda f: np.where(f.epoch == 0, "init", "end"))
    ref = ref.join(init_end.pivot_table(index=["arch", "layer"], columns="point", values="anchored_odi").add_prefix("anchored_"))
    ref["inv_pi"] = INV_PI
    ref["excess_alpha"] = ref.anchored - ref.alpha_d
    ref["excess_inv_pi"] = ref.anchored - INV_PI
    ref["end_minus_init"] = ref.anchored_end - ref.anchored_init
    ref.reindex(A.ARCH_ORDER, level=0).to_csv(OUT_CSV / "references_by_layer.csv")
    s["family_baseline_by_task"] = {f"{d}/{a}": float(g.baseline.median()) for (d, a), g in true.groupby(["dataset", "arch"])}

    # Bins per band.
    bins = band_bins()
    bins.to_csv(OUT_CSV / "band_bins.csv", index=False)
    s["band_bins"] = bins.to_dict(orient="records")

    (OUT_JSON / "offline.json").write_text(json.dumps(s, indent=2, default=float) + "\n", encoding="utf-8")
    print("written", OUT_JSON / "offline.json")


if __name__ == "__main__":
    main()
