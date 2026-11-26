"""Statistics of the representative-layer measurements written by ``anchored/revision_gpu.py``.

Reads the per-checkpoint measurement files (one CSV per checkpoint in ``<measurement dir>/<run>/shards``) or, when
those are absent, the merged tables in ``results/revision/measurements``, and reuses the definitions in
``anchored/analyses.py`` (endpoint change, coupling, annotations) and the fast cluster bootstrap in
``anchored/revision_offline.py``. Parts that compare with training records or measurement logs (accuracy
recomputation, the 60-epoch EEG-Conformer runs, the participant-disjoint retraining, the rotation audit and the
initialization check) also need those records, which accompany the trained models and are not distributed.

    python anchored/revision_gpu_analysis.py --part reproduce
    python anchored/revision_gpu_analysis.py --part partitions
    python anchored/revision_gpu_analysis.py            # all parts

Outputs: results/revision/gpu.json (one key per part) and outputs/revision/gpu_*.csv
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
import revision_offline as O

# per-checkpoint measurement files (revision_gpu.py --out); set HSRG_MEASUREMENTS to their folder
GPU = Path(os.environ.get("HSRG_MEASUREMENTS", A.ROOT.parent / "gpu_results"))
MERGED = A.RES / "revision" / "measurements"  # the same rows, one compressed table per measurement run
OUT_JSON = A.RES / "revision" / "gpu.json"
OUT_CSV = A.ROOT / "outputs" / "revision"
CACHE = OUT_CSV / "gpu_long.pkl"
MEASURE_DIRS = [f"{t}_{m}" for t in ("bci2a", "p300", "sleepedf_full", "seediv") for m in ("true", "shuffled")]
KEYS = ["dataset", "label_mode", "arch", "layer", "seed", "epoch"]
EXTRA_LAYERS = {("tsception", "temporal_blocks.1")}  # captured for shape information only (not a representative layer)
N_VAL = {"bci2a": 288, "p300": 144, "seediv": 800, "sleepedf_full": 2000}  # held-out sizes (training reports, val_shape)
SCHEMES = {"canonical": "five canonical bands", "narrow_2hz": "18 bins of 2 Hz, 4-40 Hz", "equal_power": "5 equal-power bands, 1-45 Hz"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def merged_name(run: str) -> str:
    return run.replace("/", "__") + ".csv.gz"


def read_shards(run: str, required: bool = True) -> pd.DataFrame | None:
    """Rows of one measurement run: the per-checkpoint files if present, otherwise the merged table."""
    files = sorted((GPU / run / "shards").glob("*.csv"))
    if files:
        return pd.concat([pd.read_csv(f, dtype={"label_mode": str}) for f in files], ignore_index=True)
    if (MERGED / merged_name(run)).exists():
        return pd.read_csv(MERGED / merged_name(run), dtype={"label_mode": str})
    if required:
        raise FileNotFoundError(f"no measurements for {run} in {GPU} or {MERGED}")
    return None


def load_long(refresh: bool = False) -> pd.DataFrame:
    """All rows of the eight representative-layer measurement runs, long format."""
    if CACHE.exists() and not refresh:
        return pd.read_pickle(CACHE)
    frames = [read_shards(d) for d in MEASURE_DIRS]
    long = pd.concat(frames, ignore_index=True).rename(columns={"task": "dataset"})
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    long.to_pickle(CACHE)
    return long


def wide(long: pd.DataFrame, variant: str) -> pd.DataFrame:
    sub = long[long.variant == variant]
    w = sub.pivot_table(index=KEYS + ["val_acc"], columns="metric", values="value", aggfunc="first").reset_index()
    w.columns.name = None
    return w


def annotate(frame: pd.DataFrame) -> pd.DataFrame:
    """Same annotations as analyses.load_anchored (operation group, output dimension, alpha_d, final epoch, far anchor)."""
    taxonomy = pd.read_csv(A.RES / "taxonomy" / "architecture_taxonomy_layer_rows.csv")
    groups = taxonomy[["arch", "layer", "operation_group"]].drop_duplicates()
    data = frame.merge(groups, on=["arch", "layer"], how="left")
    dims = pd.read_csv(A.RES / "gaussian" / "analytic_gaussian_rows.csv")[["dataset", "arch", "layer", "output_dim"]]
    dims = dims.drop_duplicates().groupby(["dataset", "arch", "layer"]).output_dim.first().reset_index()
    data = data.merge(dims, on=["dataset", "arch", "layer"], how="left")
    data["alpha_d"] = A.alpha_d(data["output_dim"])
    data["final_epoch"] = data.groupby("dataset").epoch.transform("max")
    data["far_anchor"] = [(a, l) in A.FAR_ANCHOR_LAYERS for a, l in zip(data.arch, data.layer)]
    if data[["operation_group", "val_acc"]].isna().any().any():
        bad = data[data.operation_group.isna()][["arch", "layer"]].drop_duplicates()
        raise ValueError(f"unmapped operation group or missing accuracy: {bad.values.tolist()}")
    return data


def revised(long: pd.DataFrame, variant: str = "canonical") -> pd.DataFrame:
    """Representative-layer table in load_anchored format, values from the full-precision re-measurement."""
    w = wide(long, variant)
    w = w[[(a, l) not in EXTRA_LAYERS for a, l in zip(w.arch, w.layer)]]
    return annotate(w)


# ---------------------------------------------------------------------------
# Part 1: agreement with the original measurements (results/anchored, results/seediv)
# ---------------------------------------------------------------------------

def expected_new(row) -> str | None:
    """Rows that are new by design (absent from the original measurements)."""
    if row.dataset == "seediv" and row.label_mode == "shuffled":
        return "SEED-IV shuffled-label geometry (new)"
    if row.dataset == "bci2a" and row.seed == 41 and row.arch in ("eegnet", "shallowconvnet"):
        return "BCI IV-2a seed 41 EEGNet/ShallowConvNet (legacy checkpoint folders)"
    if row.dataset == "p300" and row.label_mode == "true" and row.arch == "tsception" and row.seed == 46 and row.epoch in (10, 20):
        return "P300 TSception seed 46 epochs 10/20 (incomplete local copy)"
    return None


def part_reproduce(long: pd.DataFrame) -> dict:
    pub = A.load_anchored()
    new = revised(long)
    # guard: annotate() reproduces load_anchored's annotations on the original rows
    re_ann = annotate(pub[KEYS + ["val_acc", "raw_odi", "anchored_odi", "baseline", "cross", "residual"]])
    for col in ("operation_group", "output_dim", "alpha_d", "final_epoch", "far_anchor"):
        if not re_ann[col].equals(pub[col]):
            raise AssertionError(f"annotate() differs from load_anchored on {col}")
    metrics = ["raw_odi", "anchored_odi", "baseline", "cross", "residual"]
    m = pub[KEYS + ["val_acc"] + metrics].merge(new[KEYS + ["val_acc"] + metrics], on=KEYS, how="outer",
                                                suffixes=("_pub", "_new"), indicator=True)
    only_pub = m[m._merge == "left_only"]
    only_new = m[m._merge == "right_only"].copy()
    only_new["reason"] = only_new.apply(expected_new, axis=1)
    both = m[m._merge == "both"]
    out = {"rows_original": int(len(pub)), "rows_new": int(len(new)), "rows_matched": int(len(both)),
           "original_rows_not_remeasured": int(len(only_pub)),
           "new_rows_by_reason": {str(k): int(v) for k, v in only_new.reason.fillna("UNEXPECTED").value_counts().items()}}
    if len(only_pub):
        out["original_rows_not_remeasured_examples"] = only_pub[KEYS].head(10).to_dict("records")
    per = {}
    for (d, mode), g in both.groupby(["dataset", "label_mode"]):
        rec = {"rows": int(len(g)), "checkpoints": int(g.groupby(["arch", "seed", "epoch"]).ngroups),
               "val_acc_max_abs_diff": float((g.val_acc_pub - g.val_acc_new).abs().max())}
        for c in metrics:
            diff = (g[f"{c}_pub"] - g[f"{c}_new"]).abs()
            rec[f"{c}_max_abs_diff"] = float(diff.max())
            rec[f"{c}_n_above_1e-6"] = int((diff > 1e-6).sum())
        per[f"{d}/{mode}"] = rec
    out["by_task"] = per
    # where do the larger differences sit (expected: SEED-IV, TF32 in the original run)
    both = both.assign(anch_diff=(both.anchored_odi_pub - both.anchored_odi_new).abs())
    big = both[both.anch_diff > 1e-6]
    out["anchored_diff_above_1e-6_by_task_arch"] = {f"{d}/{a}": int(len(g)) for (d, a), g in big.groupby(["dataset", "arch"])}
    # precision diagnostic: differences should concentrate where the anchored response is small relative to b
    can = wide(long, "canonical")
    rb = both.merge(can[KEYS + ["r_over_b_median"]], on=KEYS, how="left")
    out["precision_diagnostic"] = {
        f"{d}": {"median_r_over_b_diff_gt_1e-5": float(g[g.anch_diff > 1e-5].r_over_b_median.median()) if (g.anch_diff > 1e-5).any() else None,
                 "median_r_over_b_diff_le_1e-6": float(g[g.anch_diff <= 1e-6].r_over_b_median.median()),
                 "spearman_absdiff_vs_r_over_b": float(stats.spearmanr(g.anch_diff, g.r_over_b_median)[0])}
        for d, g in rb.groupby("dataset") if (g.anch_diff > 1e-6).any()}
    # do the differences change any conclusion-relevant sign? (same rows, original vs recomputed values)
    keys_pub = pub[KEYS]
    new_on_pub = new.merge(keys_pub, on=KEYS, how="inner")
    d_pub, d_new = A.endpoint_changes(pub).set_index(["label_mode"] + A.KEY), A.endpoint_changes(new_on_pub).set_index(["label_mode"] + A.KEY)
    j = d_pub.join(d_new, rsuffix="_new", how="inner")
    c_pub, c_new = A.coupling(pub).set_index(A.KEY), A.coupling(new_on_pub).set_index(A.KEY)
    jc = c_pub.join(c_new, rsuffix="_new", how="inner")
    out["sign_flips_original_vs_recomputed"] = {
        "endpoint_rows": int(len(j)),
        "raw_change_sign": int((np.sign(j.raw_odi) != np.sign(j.raw_odi_new)).sum()),
        "anchored_change_sign": int((np.sign(j.anchored_odi) != np.sign(j.anchored_odi_new)).sum()),
        "opposite_flag": int((j.opposite != j.opposite_new).sum()),
        "opposite_fraction_true": [float(j[j.index.get_level_values(0) == "true"].opposite.mean()),
                                   float(j[j.index.get_level_values(0) == "true"].opposite_new.mean())],
        "coupling_rows": int(len(jc)),
        "coupling_raw_sign": int((np.sign(jc.r_raw) != np.sign(jc.r_raw_new)).sum()),
        "coupling_anchored_sign": int((np.sign(jc.r_anch) != np.sign(jc.r_anch_new)).sum()),
        "max_abs_coupling_r_diff": float(max((jc.r_raw - jc.r_raw_new).abs().max(), (jc.r_anch - jc.r_anch_new).abs().max()))}
    flips = j[(j.opposite != j.opposite_new) | (np.sign(j.anchored_odi) != np.sign(j.anchored_odi_new))]
    out["sign_flip_rows"] = flips.reset_index()[["label_mode"] + A.KEY + ["raw_odi", "raw_odi_new", "anchored_odi", "anchored_odi_new"]].to_dict("records")
    # internal self-checks of the GPU script
    out["self_check"] = {"max_abs_raw_vs_torch": float((can.raw_odi - can.torch_raw_odi).abs().max()),
                         "max_abs_anchored_vs_torch": float((can.anchored_odi - can.torch_anchored_odi).abs().max()),
                         "max_decomposition_error": float(can.decomposition_error.abs().max())}
    # held-out accuracy recomputation, from the per-run measurement logs
    out["accuracy_recomputation"] = accuracy_log_checks()
    # counts after the re-measurement: every configuration has six seeds
    seeds = new.groupby(["dataset", "label_mode", "arch"]).seed.nunique()
    out["configs_with_six_seeds"] = [int((seeds == 6).sum()), int(len(seeds))]
    ep = new.groupby(["dataset", "label_mode", "arch", "seed"]).epoch.nunique()
    out["runs_incomplete_epochs"] = {"/".join(map(str, k)): int(v) for k, v in ep[ep < ep.groupby(level=[0]).transform("max")].items()}
    m.to_csv(OUT_CSV / "gpu_reproduction_rows.csv", index=False)
    return out


def accuracy_log_checks() -> dict:
    """Parse 'acc=recomputed/recorded' lines from every measurement log (including interrupted and resumed runs)."""
    import re
    pat = re.compile(r"^(\w+) (true|shuffled) (\w+) seed=(\d+) epoch=(\d+) acc=([\d.]+)/([\d.]+)")
    rows = []
    logs = sorted((GPU / "logs").glob("measure_*"))
    if not logs:
        raise FileNotFoundError(f"measurement logs in {GPU / 'logs'}")
    for f in logs:
        if "e60" in f.name or "disjoint" in f.name:  # retraining runs: separate checkpoints with the same keys
            continue
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            mm = pat.match(line)
            if mm:
                t, mode, a, s, e, rc, rd = mm.groups()
                rows.append({"dataset": t, "label_mode": mode, "arch": a, "seed": int(s), "epoch": int(e),
                             "recomputed": float(rc), "recorded": float(rd), "log": f.name})
    df = pd.DataFrame(rows).drop_duplicates(["dataset", "label_mode", "arch", "seed", "epoch", "recomputed", "recorded"])
    df["diff"] = (df.recomputed - df.recorded).abs()
    flips = df[df["diff"] > 1e-9].copy()
    n_val = N_VAL  # logs print 4 decimals, so window counts are rounded from diff * n
    flips["windows"] = [round(r["diff"] * n_val[r.dataset]) for _, r in flips.iterrows()]
    return {"n_val": n_val,"windows_differing_max": int(flips.windows.max()) if len(flips) else 0,
            "windows_differing_hist": {int(k): int(v) for k, v in flips.windows.value_counts().items()},
            "differing_by_epoch": {int(k): int(v) for k, v in flips.epoch.value_counts().items()},
            "checkpoints_logged": int(df.groupby(["dataset", "label_mode", "arch", "seed", "epoch"]).ngroups),
            "exact": int((df["diff"] <= 1e-9).sum()), "differing": int(len(flips)), "max_abs_diff": float(df["diff"].max()),
            "differing_by_task": {f"{d}/{m}": int(len(g)) for (d, m), g in flips.groupby(["dataset", "label_mode"])},
            "differing_rows": flips.drop(columns=["log"]).to_dict("records")}


# ---------------------------------------------------------------------------
# Part 2: band partitions
# ---------------------------------------------------------------------------

def opposite_summary(data: pd.DataFrame) -> dict:
    delta = A.endpoint_changes(data)
    dt = delta[delta.label_mode == "true"].reset_index(drop=True)
    stat = lambda f, w: O.wmean(f.opposite, w)  # noqa: E731
    res = {"n": int(len(dt)), "opposite": O.boot(dt, stat),
           "by_task": {d: float(g.opposite.mean()) for d, g in dt.groupby("dataset")},
           "by_arch": {a: float(g.opposite.mean()) for a, g in dt.groupby("arch")},
           "raw_change_negative": float((dt.raw_odi < 0).mean()), "anchored_change_negative": float((dt.anchored_odi < 0).mean())}
    start = data[data.epoch == 0][["label_mode"] + A.KEY + ["raw_odi", "anchored_odi"]]
    res["relative_thresholds"] = O.opposite_relative(dt, start)  # same definition as revision_offline.opposite_relative
    f = dt.merge(start, on=["label_mode"] + A.KEY, suffixes=("", "_init"))
    res["median_relative_change"] = {"raw": float((f.raw_odi.abs() / f.raw_odi_init).median()),
                                     "anchored": float((f.anchored_odi.abs() / f.anchored_odi_init).median())}
    return res, dt


def part_partitions(long: pd.DataFrame) -> dict:
    out = {}
    # validation of the fast bootstrap path on the original measurements
    pub_res, _ = opposite_summary(A.load_anchored())
    original = json.loads((A.RES / "anchored" / "statistics.json").read_text())  # anchored/analyses.py on the original measurements
    out["validation_original"] = {"recomputed": pub_res["opposite"], "original": original["opposite_direction_true"],
                                   "n": pub_res["n"], "original_n": original["opposite_direction_n"]}
    if not np.allclose(pub_res["opposite"], original["opposite_direction_true"], atol=1e-12):
        raise AssertionError("fast bootstrap does not reproduce the opposite-direction interval of results/anchored/statistics.json")
    frames, deltas = {}, {}
    for scheme in SCHEMES:
        frames[scheme] = revised(long, scheme)
        res, dt = opposite_summary(frames[scheme])
        out[scheme] = res
        deltas[scheme] = dt.set_index(A.KEY + ["label_mode"])
    # identical trajectories across schemes (so differences are due to the partition only)
    idx = deltas["canonical"].index
    out["same_trajectories"] = all(deltas[s].index.sort_values().equals(idx.sort_values()) for s in SCHEMES)
    # agreement of the opposite flag and of each sign with the canonical partition
    for s in ("narrow_2hz", "equal_power"):
        j = deltas["canonical"].join(deltas[s], rsuffix="_alt", how="inner")
        out[f"{s}_vs_canonical"] = {
            "opposite_flag_agreement": float((j.opposite == j.opposite_alt).mean()),
            "raw_sign_agreement": float((np.sign(j.raw_odi) == np.sign(j.raw_odi_alt)).mean()),
            "anchored_sign_agreement": float((np.sign(j.anchored_odi) == np.sign(j.anchored_odi_alt)).mean())}
    # level of ODI and ordering of architectures per task (true labels, all checkpoints, as in Table 2 of the paper)
    level_rows, order = [], {}
    for scheme, f in frames.items():
        t = f[f.label_mode == "true"]
        lv = t.groupby(["dataset", "arch"]).agg(raw=("raw_odi", "mean"), anchored=("anchored_odi", "mean")).reset_index()
        lv["scheme"] = scheme
        level_rows.append(lv)
        out[f"{scheme}_mean_level"] = {"raw": A.task_mean(t, "raw_odi"), "anchored": A.task_mean(t, "anchored_odi")}
    levels = pd.concat(level_rows)
    levels.to_csv(OUT_CSV / "gpu_partition_levels.csv", index=False)
    for d, g in levels.groupby("dataset"):
        p = g.pivot(index="arch", columns="scheme", values=["raw", "anchored"])
        for metric in ("raw", "anchored"):
            for s in ("narrow_2hz", "equal_power"):
                rho = stats.spearmanr(p[(metric, "canonical")], p[(metric, s)])[0]
                order[f"{d}/{metric}/{s}"] = {"spearman_vs_canonical": float(rho),
                                              "order_canonical": p[(metric, "canonical")].sort_values(ascending=False).index.tolist(),
                                              f"order_{s}": p[(metric, s)].sort_values(ascending=False).index.tolist()}
    out["architecture_ordering"] = order
    return out


# ---------------------------------------------------------------------------
# Part 3: references and permutation nulls for anchored ODI
# ---------------------------------------------------------------------------

NULLS = {"null_channel_shuffle": "null_channel",        # channels permuted independently within each band component
         "null_time_shift": "null_time",                # each band component circularly shifted by an independent lag
         "null_cross_window": "null_xwin",              # different bands taken from different windows
         "null_cross_window_same_band": "null_xwin_same"}  # the same band taken from different windows
REFS = ["alpha_d", "inv_pi", "null_channel", "null_time", "null_xwin", "null_xwin_same"]


def column(long: pd.DataFrame, variant: str, metric: str, name: str) -> pd.DataFrame:
    sub = long[(long.variant == variant) & (long.metric == metric)]
    return sub[KEYS + ["value"]].rename(columns={"value": name})


def layer_order(frame: pd.DataFrame) -> pd.DataFrame:
    order = {(a, l): i for i, (a, l) in enumerate(pd.read_csv(A.RES / "taxonomy" / "architecture_taxonomy_layer_rows.csv")[["arch", "layer"]]
                                                 .drop_duplicates().itertuples(index=False, name=None))}
    frame = frame.copy()
    frame["_a"] = frame.arch.map({a: i for i, a in enumerate(A.ARCH_ORDER)})
    frame["_l"] = [order.get((a, l), 999) for a, l in zip(frame.arch, frame.layer)]
    return frame.sort_values(["_a", "_l"]).drop(columns=["_a", "_l"])


def with_references(long: pd.DataFrame) -> pd.DataFrame:
    t = revised(long)
    t = t[t.label_mode == "true"]
    for v, nm in NULLS.items():
        t = t.merge(column(long, v, "anchored_odi", nm), on=KEYS, how="left")
    t["inv_pi"] = 1.0 / np.pi  # frac_nonneg_r is already a canonical column
    if t[REFS].isna().any().any():
        raise ValueError("missing reference values")
    return t.reset_index(drop=True)


def part_references(long: pd.DataFrame) -> dict:
    t = with_references(long)
    out = {"n_measurements": int(len(t)),
           "fraction_above": {r: float((t.anchored_odi > t[r]).mean()) for r in REFS}}
    # per representative layer (pooled over tasks, epochs and seeds, as in Table 3)
    agg = {"anchored": ("anchored_odi", "mean"), "raw": ("raw_odi", "mean"), "baseline_median": ("baseline", "median"),
           "frac_nonneg_r": ("frac_nonneg_r", "mean"), "n": ("anchored_odi", "size"),
           **{r: (r, "mean") for r in REFS}}
    lay = t.groupby(["arch", "layer", "operation_group"]).agg(**agg).reset_index()
    for r in REFS:
        lay[f"above_{r}"] = t.assign(x=t.anchored_odi > t[r]).groupby(["arch", "layer", "operation_group"]).x.mean().values
    lay = layer_order(lay)
    lay.to_csv(OUT_CSV / "gpu_references_by_layer.csv", index=False)
    # per architecture: mean excess over each reference with cluster-bootstrap intervals
    arch_rows = []
    for arch, g in t.groupby("arch"):
        g = g.reset_index(drop=True)
        row = {"arch": arch, "n": int(len(g)), "anchored": float(g.anchored_odi.mean())}
        for r in REFS:
            row[f"excess_{r}"] = O.boot(g.assign(x=g.anchored_odi - g[r]), lambda f, w: O.wmean(f.x, w))
            row[f"above_{r}"] = float((g.anchored_odi > g[r]).mean())
        arch_rows.append(row)
    out["by_arch"] = {r["arch"]: r for r in arch_rows}
    # per task and architecture (supplementary table analogue)
    ta = t.groupby(["dataset", "arch"]).apply(lambda g: pd.Series({f"excess_{r}": (g.anchored_odi - g[r]).mean() for r in REFS}),
                                              include_groups=False).reset_index()
    ta.to_csv(OUT_CSV / "gpu_references_by_task_arch.csv", index=False)
    out["by_task_arch"] = {f"{d}/{a}": {k: float(v) for k, v in r.items() if k.startswith("excess")} for (d, a), r in ta.set_index(["dataset", "arch"]).iterrows()}
    # initialization versus end of training: is the band-specific part (anchored - null) created by training?
    stage = t[(t.epoch == 0) | (t.epoch == t.final_epoch)].assign(stage=lambda f: np.where(f.epoch == 0, "init", "final"))
    out["excess_by_stage"] = {f"{a}/{s}": {r: float((g.anchored_odi - g[r]).mean()) for r in ("alpha_d", "null_xwin", "null_channel", "null_time")}
                              for (a, s), g in stage.groupby(["arch", "stage"])}
    # non-negativity: 1/pi is the independent-input reference only for non-negative features
    out["frac_nonneg_r_by_arch"] = {a: float(g.frac_nonneg_r.mean()) for a, g in t.groupby("arch")}
    out["layers_mostly_nonneg"] = lay[lay.frac_nonneg_r > 0.95][["arch", "layer", "frac_nonneg_r", "anchored", "inv_pi"]].to_dict("records")
    return out


# ---------------------------------------------------------------------------
# Part 4: ShallowConvNet logarithm floor
# ---------------------------------------------------------------------------

def part_logeps(long: pd.DataFrame) -> dict:
    s = long[(long.arch == "shallowconvnet") & long.variant.str.startswith("log_eps")]
    can = wide(long[long.arch == "shallowconvnet"], "canonical")
    out = {"note": "Braindecode 1.2.0 SafeLog default epsilon = 1e-6 (framework default); the canonical measurement is that setting, "
                   "the GPU script re-ran the model with epsilon 1e-4, 1e-8 and 1e-12 (floor fractions at 'pool' for all four)."}
    # canonical rows at the two log-dependent layers stand for epsilon = 1e-6
    c6 = can[can.layer.isin(["pool_nonlin_exp", "logits"])].melt(id_vars=KEYS, value_vars=["raw_odi", "anchored_odi", "baseline"],
                                                                  var_name="metric", value_name="value")
    c6["variant"] = "log_eps_1e-06"
    s = pd.concat([s[KEYS + ["variant", "metric", "value"]], c6], ignore_index=True)
    final = s.groupby("dataset").epoch.transform("max")
    s = s.assign(stage=np.select([s.epoch == 0, s.epoch == final], ["init", "final"], "mid"))
    rows = []
    for (mode, layer, variant, stage, metric), g in s.groupby(["label_mode", "layer", "variant", "stage", "metric"]):
        rows.append({"label_mode": mode, "layer": layer, "eps": float(variant.split("_")[-1]), "stage": stage, "metric": metric,
                     "median": float(g.value.median()), "min": float(g.value.min()), "max": float(g.value.max()), "n": int(len(g))})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT_CSV / "gpu_logeps.csv", index=False)
    true = tab[(tab.label_mode == "true") & tab.stage.isin(["init", "final"])]
    out["summary_true"] = {f"{r.layer}/{r.stage}/eps={r.eps:g}/{r.metric}": r["median"] for _, r in true.iterrows()}
    # all checkpoints (true labels) pooled, as reported in Section 3.2
    allck = s[(s.label_mode == "true") & s.layer.isin(["pool_nonlin_exp", "logits"])]
    out["pooled_true_medians"] = {f"eps={float(v.split('_')[-1]):g}/{m}": float(g.value.median())
                                  for (v, m), g in allck.groupby(["variant", "metric"])}
    # does epsilon change the direction of the endpoint change at the two log-dependent layers?
    ends = s[s.metric.isin(["raw_odi", "anchored_odi"]) & s.layer.isin(["pool_nonlin_exp", "logits"]) & s.stage.isin(["init", "final"])]
    piv = ends.pivot_table(index=["dataset", "label_mode", "layer", "seed", "variant", "metric"], columns="stage", values="value")
    piv["sign"] = np.sign(piv["final"] - piv["init"])
    sg = piv["sign"].unstack("metric")
    sg["opposite"] = sg.raw_odi != sg.anchored_odi
    by_eps = sg.reset_index().groupby(["label_mode", "variant"]).agg(opposite=("opposite", "mean"), anchored_up=("anchored_odi", lambda x: float((x > 0).mean())), n=("opposite", "size"))
    out["endpoint_by_eps"] = {f"{m}/{v}": {k: float(x) for k, x in r.items()} for (m, v), r in by_eps.iterrows()}
    ref = sg.xs("log_eps_1e-06", level="variant")
    out["anchored_sign_agreement_with_default"] = {v: float((sg.xs(v, level="variant").anchored_odi == ref.anchored_odi).mean())
                                                   for v in sorted(set(sg.index.get_level_values("variant")))}
    return out


# ---------------------------------------------------------------------------
# Part 5: baseline versus band-response norms and low-amplitude references
# ---------------------------------------------------------------------------

def part_norms(long: pd.DataFrame) -> dict:
    base = revised(long)
    t = base[base.label_mode == "true"]  # b_norm, r_norm_mean, r_over_b_* are canonical columns
    for eta in ("0.1", "0.01"):
        t = t.merge(column(long, f"anchor_scaled_{eta}", "anchored_odi", f"anch_eta{eta}"), on=KEYS, how="left")
        t = t.merge(column(long, f"anchor_scaled_{eta}", "anchor_distance_to_zero", f"dist_eta{eta}"), on=KEYS, how="left")
    out = {}
    t = t.assign(stage=np.select([t.epoch == 0, t.epoch == t.final_epoch], ["init", "final"], "mid"))
    lay = t[t.stage != "mid"].groupby(["arch", "layer", "stage"]).agg(
        b_norm=("b_norm", "median"), r_norm=("r_norm_mean", "median"), r_over_b=("r_over_b_median", "median"),
        baseline=("baseline", "median"), anchored=("anchored_odi", "median"), anch_eta01=("anch_eta0.01", "median"),
        anch_eta1=("anch_eta0.1", "median"), dist_eta01=("dist_eta0.01", "median"), dist_eta1=("dist_eta0.1", "median")).reset_index()
    layer_order(lay).to_csv(OUT_CSV / "gpu_norms_by_layer.csv", index=False)
    out["spearman_baseline_vs_r_over_b"] = float(stats.spearmanr(t.baseline, t.r_over_b_median)[0])
    out["r_over_b_median_by_arch"] = {a: float(g.r_over_b_median.median()) for a, g in t.groupby("arch")}
    out["frac_r_over_b_below_1_by_arch"] = {a: float((g.r_over_b_median < 1).mean()) for a, g in t.groupby("arch")}
    # low-amplitude reference: anchored ODI and the central result with the anchor eta * x instead of 0
    for eta in ("0.01", "0.1"):
        col = f"anch_eta{eta}"
        diff = (t[col] - t.anchored_odi).abs()
        alt = t.assign(anchored_odi=t[col])
        res, dt = opposite_summary(alt)
        out[f"eta_{eta}"] = {"median_abs_diff_vs_zero_anchor": float(diff.median()), "p95_abs_diff": float(diff.quantile(0.95)),
                             "median_abs_diff_by_arch": {a: float(g.median()) for a, g in diff.groupby(t.arch)},
                             "max_abs_diff_layer": t.loc[diff.idxmax(), ["arch", "layer"]].tolist(),
                             "opposite": res["opposite"], "opposite_by_arch": res["by_arch"], "n": res["n"],
                             "median_anchor_distance_rel_b": float(t[f"dist_eta{eta}"].median())}
    return out


# ---------------------------------------------------------------------------
# Part 6: branches of the multi-branch layers
# ---------------------------------------------------------------------------

def part_branches(long: pd.DataFrame) -> dict:
    sub = long[(long.arch == "tsception") & long.layer.isin(["batch_temporal_lay", "batch_spatial_lay"]) & (long.label_mode == "true")]
    piv = sub.pivot_table(index=KEYS, columns=["variant", "metric"], values="value").reset_index()
    piv.columns = ["/".join(c).strip("/") if isinstance(c, tuple) else c for c in piv.columns]
    out = {"n_measurements": int(len(piv))}
    for layer, g in piv.groupby("layer"):
        g = g.dropna(axis=1, how="all")  # the spatial layer has two branches, the temporal layer three
        variants = sorted({c.split("/")[0] for c in g.columns if "/" in c and c.split("/")[0].startswith("branch_")})
        rec = {"merged": {"raw": float(g["canonical/raw_odi"].mean()), "anchored": float(g["canonical/anchored_odi"].mean())}}
        for v in variants:
            rec[v] = {"raw": float(g[f"{v}/raw_odi"].mean()), "anchored": float(g[f"{v}/anchored_odi"].mean())}
            if f"{v}/norm_share" in g:
                rec[v]["norm_share"] = float(g[f"{v}/norm_share"].mean())
        rec["max_abs_diff_normalized_vs_merged"] = {
            m: float((g[f"branch_normalized/{m}"] - g[f"canonical/{m}"]).abs().max()) for m in ("raw_odi", "anchored_odi")}
        # endpoint directions: merged vs branch-normalized vs each branch
        g = g.assign(final=g.groupby("dataset").epoch.transform("max"))
        st, en = g[g.epoch == 0].set_index(["dataset", "seed"]), g[g.epoch == g.final].set_index(["dataset", "seed"])
        d = (en.drop(columns=["arch", "layer", "label_mode", "epoch", "final"]) - st.drop(columns=["arch", "layer", "label_mode", "epoch", "final"]))
        def opp(prefix):
            return np.sign(d[f"{prefix}/raw_odi"]) != np.sign(d[f"{prefix}/anchored_odi"])
        rec["endpoint"] = {"n": int(len(d)), "opposite_merged": float(opp("canonical").mean()),
                           "opposite_branch_normalized": float(opp("branch_normalized").mean()),
                           "opposite_flag_agreement": float((opp("canonical") == opp("branch_normalized")).mean()),
                           "anchored_sign_agreement": float((np.sign(d["canonical/anchored_odi"]) == np.sign(d["branch_normalized/anchored_odi"])).mean()),
                           "raw_sign_agreement": float((np.sign(d["canonical/raw_odi"]) == np.sign(d["branch_normalized/raw_odi"])).mean()),
                           **{f"opposite_{v}": float(opp(v).mean()) for v in variants if v != "branch_normalized"}}
        out[layer] = rec
    return out


# ---------------------------------------------------------------------------
# Part 7: linear probes and nested explained variance
# ---------------------------------------------------------------------------

REDUCED = ["cka_input", "rsa_input_spearman", "rsa_label_spearman", "activation_rank"]


def design(frame: pd.DataFrame, cont: list[str], fixed: list[str]) -> np.ndarray:
    """Same design as pipelines/analyze_representation_metrics.model_matrix (z-scored covariates, log1p rank, dummies)."""
    cols = [np.ones(len(frame))]
    for c in cont:
        v = frame[c].to_numpy(dtype=float)
        if c == "activation_rank":
            v = np.log1p(v)
        sd = float(np.std(v))
        if sd > 1e-12:
            cols.append((v - v.mean()) / sd)
    for c in fixed:
        vals = frame[c].astype(str).to_numpy()
        for cat in sorted(set(vals))[1:]:
            cols.append((vals == cat).astype(float))
    return np.column_stack(cols)


def r2(y: np.ndarray, x: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ beta
    return 1.0 - float(res @ res) / float(((y - y.mean()) ** 2).sum())


def delta_r2(frame: pd.DataFrame, base: list[str], added: list[str], fixed: list[str], n_boot: int = 1000, seed: int = 2026) -> dict:
    f = frame.dropna(subset=["val_acc", *base, *added]).reset_index(drop=True)
    y = f.val_acc.to_numpy(dtype=float)
    xr, xf = design(f, base, fixed), design(f, base + added, fixed)
    est = r2(y, xf) - r2(y, xr)
    key = f.dataset.astype(str) + "|" + f.arch.astype(str) + "|" + f["mode"].astype(str) + "|" + f.seed.astype(str)
    groups = [np.flatnonzero(key.to_numpy() == k) for k in sorted(key.unique())]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boots.append(r2(y[idx], xf[idx]) - r2(y[idx], xr[idx]))
    return {"n": int(len(f)), "r2_base": float(r2(y, xr)), "r2_full": float(r2(y, xf)), "delta_r2": float(est),
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def part_probes(long: pd.DataFrame) -> dict:
    joined = pd.read_csv(A.RES / "taxonomy" / "joined_layer_checkpoint_metrics.csv")
    groups = pd.read_csv(A.RES / "taxonomy" / "architecture_taxonomy_layer_rows.csv")[["arch", "layer", "operation_group"]].drop_duplicates()
    joined = joined.merge(groups, on=["arch", "layer"], how="left")
    clean = joined[~((joined.dataset == "p300") & (joined.arch == "atcnet"))]
    fixed = ["dataset", "arch", "mode", "seed", "operation_group"]
    out = {"validation_original": {
        "true_only": delta_r2(clean[clean["mode"] == "true"], REDUCED, ["hsdd_odi"], fixed),
        "all_modes": delta_r2(clean, REDUCED, ["hsdd_odi"], fixed, n_boot=200)}}
    # probe table (representative layers, true labels)
    probes = pd.concat([read_shards(f"probe_{t}") for t in ("bci2a", "p300", "sleepedf_full", "seediv")],
                       ignore_index=True).rename(columns={"task": "dataset"})
    out["probe_rows"] = int(len(probes))
    rev = revised(long)
    rev = rev[rev.label_mode == "true"][["dataset", "arch", "seed", "epoch", "layer", "raw_odi", "anchored_odi"]]
    rev = rev.rename(columns={"raw_odi": "heldout_raw_odi", "anchored_odi": "heldout_anchored_odi"})
    t = clean[clean["mode"] == "true"].merge(probes, on=["dataset", "arch", "seed", "epoch", "layer"], how="inner") \
        .merge(rev, on=["dataset", "arch", "seed", "epoch", "layer"], how="inner")
    out["merged_rows"] = int(len(t))
    out["merged_by_task"] = {d: int(len(g)) for d, g in t.groupby("dataset")}
    probe_cols = ["band_probe", "label_probe_band_mean", "label_probe_full"]
    models = {
        "odi_raw_fullcache": (REDUCED, ["hsdd_odi"]),
        "odi_raw_heldout": (REDUCED, ["heldout_raw_odi"]),
        "odi_anchored_heldout": (REDUCED, ["heldout_anchored_odi"]),
        "band_probe": (REDUCED, ["band_probe"]),
        "label_probe_band_mean": (REDUCED, ["label_probe_band_mean"]),
        "label_probe_full": (REDUCED, ["label_probe_full"]),
        "all_probes": (REDUCED, probe_cols),
        "raw_odi_beyond_probes": (REDUCED + probe_cols, ["heldout_raw_odi"]),
        "anchored_odi_beyond_probes": (REDUCED + probe_cols, ["heldout_anchored_odi"]),
        "probes_beyond_raw_odi": (REDUCED + ["heldout_raw_odi"], probe_cols),
    }
    out["nested_true_rep_layers"] = {k: delta_r2(t, b, a, fixed) for k, (b, a) in models.items()}
    # what the band-identity probe measures relative to ODI: within (task, architecture) association across layers/checkpoints
    within = []
    for (d, a), g in t.groupby(["dataset", "arch"]):
        if len(g) > 10:
            within.append({"dataset": d, "arch": a,
                           "rho_band_probe_raw": stats.spearmanr(g.band_probe, g.heldout_raw_odi)[0],
                           "rho_band_probe_anchored": stats.spearmanr(g.band_probe, g.heldout_anchored_odi)[0],
                           "rho_label_full_acc": stats.spearmanr(g.label_probe_full, g.val_acc)[0]})
    w = pd.DataFrame(within)
    out["within_task_arch_spearman_median"] = {c: float(w[c].median()) for c in w.columns if c.startswith("rho")}
    out["probe_levels_by_arch"] = {a: {c: float(g[c].mean()) for c in probe_cols} for a, g in t.groupby("arch")}
    t.to_csv(OUT_CSV / "gpu_probe_table.csv", index=False)
    # all label modes (true + shuffled networks; probe labels are always the true held-out labels)
    sframes = [read_shards(f"probe_{tk}_shuffled", required=False) for tk in ("bci2a", "p300", "sleepedf_full", "seediv")]
    if any(f is not None for f in sframes):
        sp = pd.concat([f for f in sframes if f is not None], ignore_index=True).rename(columns={"task": "dataset", "label_mode": "mode"})
        tp = probes.assign(mode="true").drop(columns=["label_mode"], errors="ignore")
        allp = pd.concat([tp, sp], ignore_index=True)
        rv = revised(long)[["dataset", "label_mode", "arch", "seed", "epoch", "layer", "raw_odi", "anchored_odi"]] \
            .rename(columns={"label_mode": "mode", "raw_odi": "heldout_raw_odi", "anchored_odi": "heldout_anchored_odi"})
        ta = clean.merge(allp, on=["dataset", "mode", "arch", "seed", "epoch", "layer"], how="inner") \
            .merge(rv, on=["dataset", "mode", "arch", "seed", "epoch", "layer"], how="inner")
        out["all_modes_rows"] = int(len(ta))
        out["all_modes_rows_by_mode"] = {m: int(len(g)) for m, g in ta.groupby("mode")}
        out["nested_all_modes_rep_layers"] = {k: delta_r2(ta, b, a, fixed) for k, (b, a) in models.items()}
        out["probe_levels_shuffled_by_arch"] = {a: {c: float(g[c].mean()) for c in probe_cols} for a, g in ta[ta["mode"] == "shuffled"].groupby("arch")}
    return out


# ---------------------------------------------------------------------------
# Part 8: held-out-subject (rotation) networks, participant level
# ---------------------------------------------------------------------------

def spearman_boot(x: np.ndarray, y: np.ndarray, n_boot: int = 5000, seed: int = A.RNG_SEED) -> list:
    rng = np.random.default_rng(seed)
    est = stats.spearmanr(x, y)[0]
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.unique(x[i]).size > 1 and np.unique(y[i]).size > 1:
            vals.append(stats.spearmanr(x[i], y[i])[0])
    return [float(est), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), float(stats.spearmanr(x, y)[1])]


def part_rotation(long: pd.DataFrame) -> dict:
    groups = pd.read_csv(A.RES / "taxonomy" / "architecture_taxonomy_layer_rows.csv")
    groups = groups[groups.dataset == "bci2a"][["arch", "layer", "operation_group"]].drop_duplicates() \
        if "dataset" in groups.columns else groups[["arch", "layer", "operation_group"]].drop_duplicates()
    out = {}
    # (1) the original subject-level correlation from the training-audit ODI (all layers of the group)
    rows = []
    audits = sorted(O.REPORTS.joinpath("bci2a_rotated_subject").glob("*_true_seed*.json"))
    if not audits:
        raise FileNotFoundError(f"rotation training audits in {O.REPORTS / 'bci2a_rotated_subject'}")
    for f in audits:
        arch, subject, _, seed = f.stem.replace("_true_", "_true_").split("_")[0], f.stem.split("_")[1], None, int(f.stem.split("seed")[1])
        d = json.loads(f.read_text(encoding="utf-8"))
        for layer, v in d["layers"].items():
            rows.append({"arch": arch, "subject": subject, "seed": seed, "layer": layer,
                         "odi_audit": v["band_orthogonality"]["output_mean_abs_offdiag_cosine_mean"],
                         "best_acc": d["training"]["best_val_acc"], "final_acc": d["training"]["final_val_acc"]})
    aud = pd.DataFrame(rows).merge(groups, on=["arch", "layer"], how="left")
    out["audit_unmapped_layers"] = sorted({f"{a}/{l}" for a, l in aud[aud.operation_group.isna()][["arch", "layer"]].itertuples(index=False)})
    rep = {}
    for (a, g), sub in aud.dropna(subset=["operation_group"]).groupby(["arch", "operation_group"]):
        per = sub.groupby(["subject", "seed"]).agg(odi=("odi_audit", "mean"), best=("best_acc", "first")).groupby("subject").mean()
        rep[f"{a}/{g}"] = float(stats.spearmanr(per.odi, per.best)[0])
    out["reproduction_audit_odi_vs_best"] = rep
    out["original_atcnet_classifier"] = -0.7333333333333333
    # (2) held-out canonical raw and anchored ODI at the representative layers (final weights)
    # the representative-layer analysis uses the stage-based operation groups (supplementary table S3)
    rot = regroup(read_shards("rotation").merge(groups, on=["arch", "layer"], how="left"))
    if set(rot.label_mode) != {"true", "shuffled"} or rot.operation_group.isna().any():
        raise ValueError("rotation shards: unexpected label modes or unmapped layers")
    out["rotation_rows"] = int(len(rot))
    out["accuracy_final_recomputed_vs_history_max_abs"] = float((rot.final_acc_recomputed - rot.final_acc_history).abs().max())
    out["best_epoch_true"] = {a: [float(g.best_epoch.mean()), int(g.best_epoch.min()), int(g.best_epoch.max())]
                              for a, g in rot[rot.label_mode == "true"].drop_duplicates(["arch", "subject", "seed"]).groupby("arch")}
    true = rot[rot.label_mode == "true"]
    res = []
    for (a, g), sub in true.groupby(["arch", "operation_group"]):
        per = sub.groupby(["subject", "seed"]).agg(raw=("raw_odi", "mean"), anch=("anchored_odi", "mean"),
                                                   best=("best_acc_history", "first"), final=("final_acc_history", "first")).groupby("subject").mean()
        for odi in ("raw", "anch"):
            for acc in ("final", "best"):
                est, lo, hi, p = spearman_boot(per[odi].to_numpy(), per[acc].to_numpy())
                res.append({"arch": a, "operation_group": g, "odi": odi, "accuracy": acc, "rho": est, "ci_low": lo, "ci_high": hi,
                            "p": p, "n_subjects": int(len(per)), "layers": ",".join(sorted(sub.layer.unique()))})
    tab = pd.DataFrame(res)
    tab.to_csv(OUT_CSV / "gpu_rotation_subject_correlations.csv", index=False)
    out["n_tests"] = int(len(tab))
    out["n_p_below_0.05"] = int((tab.p < 0.05).sum())
    out["atcnet"] = tab[tab.arch == "atcnet"].drop(columns=["arch"]).to_dict("records")
    out["significant"] = tab[tab.p < 0.05].to_dict("records")
    return out


# ---------------------------------------------------------------------------
# Part 9: doubled epoch budget for EEG-Conformer on BCI IV-2a
# ---------------------------------------------------------------------------

def part_e60(long: pd.DataFrame) -> dict:
    out = {}
    seeds = range(41, 47)
    hist_rows, orig_rows = [], []
    for s in seeds:
        h = json.loads((GPU / "training" / f"eegconformer_bci2a_e60_true_seed{s}.json").read_text())["history"]
        hist_rows += [{"seed": s, **r} for r in h]
        o = json.loads(O.report_path("bci2a", "eegconformer", "true", s).read_text())["history"]
        orig_rows += [{"seed": s, **r} for r in o]
    h60, h30 = pd.DataFrame(hist_rows), pd.DataFrame(orig_rows)
    h60.to_csv(OUT_CSV / "gpu_e60_history.csv", index=False)
    j = h60[h60.epoch <= 30].merge(h30, on=["seed", "epoch"], suffixes=("_e60", "_orig"))
    out["first30_vs_original"] = {"rows": int(len(j)), "val_acc_max_abs_diff": float((j.val_acc_e60 - j.val_acc_orig).abs().max()),
                                  "val_acc_identical_fraction": float((j.val_acc_e60 - j.val_acc_orig).abs().lt(1e-9).mean()),
                                  "train_loss_max_abs_diff": float((j.train_loss_e60 - j.train_loss_orig).abs().max())}

    def summ(df, ep):
        v = df[df.epoch == ep].val_acc
        return [float(v.mean()), float(v.std(ddof=1))]
    best60 = h60.loc[h60.groupby("seed").val_acc.idxmax()]
    best30 = h60[h60.epoch <= 30].loc[h60[h60.epoch <= 30].groupby("seed").val_acc.idxmax()]
    out["accuracy"] = {"original_final_ep30": summ(h30, 30), "e60_ep30": summ(h60, 30), "e60_ep60": summ(h60, 60),
                       "e60_best_over_60": [float(best60.val_acc.mean()), float(best60.val_acc.std(ddof=1))],
                       "e60_best_epoch": best60.epoch.tolist(),
                       "e60_best_within_30": [float(best30.val_acc.mean()), float(best30.val_acc.std(ddof=1))],
                       "val_loss_ep15_ep30_ep60": [float(h60[h60.epoch == e].val_loss.mean()) for e in (15, 30, 60)],
                       "train_acc_ep30_ep60": [float(h60[h60.epoch == e].train_acc.mean()) for e in (30, 60)],
                       "paired_ep60_minus_ep30": float((h60[h60.epoch == 60].set_index("seed").val_acc - h60[h60.epoch == 30].set_index("seed").val_acc).mean())}
    # geometry of the 60-epoch runs at the representative layers
    e = read_shards("e60/bci2a_true")
    e = e[e.variant == "canonical"].pivot_table(index=["arch", "seed", "epoch", "layer", "val_acc"], columns="metric", values="value").reset_index()
    out["e60_checkpoints"] = int(e.groupby(["seed", "epoch"]).ngroups)
    k = ["seed", "layer"]
    st = e[e.epoch == 0].set_index(k)
    rows = {}
    for end in (30, 60):
        en = e[e.epoch == end].set_index(k)
        d = (en[["raw_odi", "anchored_odi"]] - st[["raw_odi", "anchored_odi"]]).dropna()
        d["opposite"] = np.sign(d.raw_odi) != np.sign(d.anchored_odi)
        rows[end] = d
        out[f"endpoint_0_to_{end}"] = {"n": int(len(d)), "opposite": float(d.opposite.mean()),
                                       "raw_down": float((d.raw_odi < 0).mean()), "anchored_up": float((d.anchored_odi > 0).mean()),
                                       "raw_change_mean": float(d.raw_odi.mean()), "anchored_change_mean": float(d.anchored_odi.mean())}
    jj = rows[30].join(rows[60], lsuffix="_30", rsuffix="_60")
    out["direction_agreement_30_vs_60"] = {"raw": float((np.sign(jj.raw_odi_30) == np.sign(jj.raw_odi_60)).mean()),
                                           "anchored": float((np.sign(jj.anchored_odi_30) == np.sign(jj.anchored_odi_60)).mean()),
                                           "opposite_flag": float((jj.opposite_30 == jj.opposite_60).mean())}
    # coupling over 60 epochs vs over the first 30 (same networks)
    for lim in (30, 60):
        sub = e[e.epoch <= lim]
        cp = sub.groupby(k).apply(lambda g: pd.Series({"r_raw": np.corrcoef(g.raw_odi, g.val_acc)[0, 1],
                                                        "r_anch": np.corrcoef(g.anchored_odi, g.val_acc)[0, 1]}), include_groups=False)
        out[f"coupling_upto_{lim}"] = {"raw_positive": float((cp.r_raw > 0).mean()), "anchored_positive": float((cp.r_anch > 0).mean()),
                                       "agree": float((np.sign(cp.r_raw) == np.sign(cp.r_anch)).mean()), "n": int(len(cp))}
    # geometry of the original 30-epoch networks for comparison (same layers, six seeds)
    pub = revised(long)
    pc = pub[(pub.dataset == "bci2a") & (pub.label_mode == "true") & (pub.arch == "eegconformer")]
    dpub = A.endpoint_changes(pc)
    out["original_30_epoch_endpoint"] = {"n": int(len(dpub)), "opposite": float(dpub.opposite.mean()),
                                         "raw_down": float((dpub.raw_odi < 0).mean()), "anchored_up": float((dpub.anchored_odi > 0).mean())}
    lay = e[e.epoch.isin([0, 30, 60])].groupby(["layer", "epoch"])[["raw_odi", "anchored_odi"]].mean().unstack("epoch")
    layer_order(lay.reset_index().assign(arch="eegconformer")).to_csv(OUT_CSV / "gpu_e60_layers.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# Part 10: Sleep-EDF retrained without the shared participant
# ---------------------------------------------------------------------------

def part_disjoint(long: pd.DataFrame) -> dict:
    out = {}
    dj = read_shards("disjoint/sleepedf_full_true").rename(columns={"task": "dataset"})
    dj = annotate(wide(dj, "canonical").pipe(lambda w: w[[(a, l) not in EXTRA_LAYERS for a, l in zip(w.arch, w.layer)]]))
    out["checkpoints"] = int(dj.groupby(["arch", "seed", "epoch"]).ngroups)
    meta = {}
    for f in sorted((GPU / "training").glob("*_sleepedf_full_disjoint_true_seed*.json")):
        d = json.loads(f.read_text())
        meta[f.stem] = d["disjoint"]["dropped_training_recordings"]
    out["runs"] = len(meta)
    import re
    accs = [tuple(map(float, m.groups())) for m in re.finditer(r"acc=([\d.]+)/([\d.]+)", (GPU / "logs" / "measure_disjoint.log").read_text())]
    gaps = [round(abs(a - b) * N_VAL["sleepedf_full"]) for a, b in accs]
    out["accuracy_recomputation"] = {"checkpoints": len(accs), "exact": sum(g == 0 for g in gaps),
                                     "windows_differing": {int(k): gaps.count(k) for k in sorted(set(gaps)) if k}}
    out["dropped_recordings_all_runs"] = sorted({r for v in meta.values() for r in v})
    orig = revised(long)
    orig = orig[(orig.dataset == "sleepedf_full") & (orig.label_mode == "true")]
    # accuracy at the end of training, paired by seed
    fin = lambda f: f[f.epoch == f.epoch.max()].groupby(["arch", "seed"]).val_acc.first()  # noqa: E731
    acc = pd.concat({"disjoint": fin(dj), "original": fin(orig)}, axis=1)
    out["final_accuracy"] = {a: {"disjoint": [float(g.disjoint.mean()), float(g.disjoint.std(ddof=1))],
                                 "original": [float(g.original.mean()), float(g.original.std(ddof=1))],
                                 "paired_diff": float((g.disjoint - g.original).mean())}
                             for a, g in acc.groupby(level="arch")}
    out["final_accuracy_max_abs_arch_mean_diff"] = float(max(abs(v["paired_diff"]) for v in out["final_accuracy"].values()))
    # geometry agreement at identical layers, seeds and epochs (different networks: new training set and nondeterministic training)
    j = dj.merge(orig, on=["arch", "layer", "seed", "epoch"], suffixes=("", "_orig"))
    out["geometry_agreement"] = {c: {"pearson": float(stats.pearsonr(j[c], j[f"{c}_orig"])[0]),
                                     "median_abs_diff": float((j[c] - j[f"{c}_orig"]).abs().median())}
                                 for c in ("raw_odi", "anchored_odi", "baseline")}
    out["epoch0_identical_max_abs"] = float((j[j.epoch == 0].raw_odi - j[j.epoch == 0].raw_odi_orig).abs().max())
    # central summaries with the retrained networks
    for name, frame in (("disjoint", dj), ("original", orig)):
        res, dt = opposite_summary(frame.assign(label_mode="true"))
        cp = A.coupling(frame.assign(label_mode="true"))
        st = frame[~frame.far_anchor]
        out[f"summary_{name}"] = {
            "opposite": float(dt.opposite.mean()), "n": int(len(dt)), "opposite_by_arch": res["by_arch"],
            "raw_change_negative": res["raw_change_negative"], "coupling_agreement": float(cp.agree.mean()),
            "coupling_raw_positive": float((cp.r_raw > 0).mean()), "coupling_anchored_positive": float((cp.r_anch > 0).mean()),
            "baseline_median_by_family": {k: float(v) for k, v in st.groupby(st.arch.isin(A.ATTENTION).map({True: "attention_fusion", False: "compact_conv"})).baseline.median().items()}}
    d1, d2 = A.endpoint_changes(dj.assign(label_mode="true")), A.endpoint_changes(orig.assign(label_mode="true"))
    jj = d1.merge(d2, on=["label_mode"] + A.KEY, suffixes=("", "_orig"))
    out["endpoint_sign_agreement"] = {"raw": float((np.sign(jj.raw_odi) == np.sign(jj.raw_odi_orig)).mean()),
                                      "anchored": float((np.sign(jj.anchored_odi) == np.sign(jj.anchored_odi_orig)).mean()),
                                      "opposite_flag": float((jj.opposite == jj.opposite_orig).mean()), "n": int(len(jj))}
    # pooled four-task opposite fraction with the Sleep-EDF networks replaced by the retrained ones
    full = revised(long)
    swapped = pd.concat([full[~((full.dataset == "sleepedf_full") & (full.label_mode == "true"))],
                         dj.assign(label_mode="true")[full.columns.intersection(dj.columns)]], ignore_index=True)
    res, _ = opposite_summary(swapped)
    out["pooled_opposite_with_retrained_sleep"] = res["opposite"]
    # cross-task sign rules (representative layers) with the retrained Sleep-EDF networks (their geometry and accuracy)
    rules = {}
    for label, frame in (("with_init", swapped), ("without_init", swapped[swapped.epoch > 0])):
        coup = A.coupling(frame)
        for col, name in (("r_raw", "raw"), ("r_anch", "anchored")):
            for scheme, c in (("alternative", coup), ("stage_based", regroup(coup))):
                rules[f"{label}/{name}/{scheme}"] = O.sign_rule_summary(c, col, A.TASKS)
    out["sign_rules_with_retrained_sleep"] = rules
    # label control with participant-disjoint networks in both label conditions
    ds = read_shards("disjoint_shuffled/sleepedf_full_shuffled", required=False)
    out["shuffled_checkpoints"] = int(ds.groupby(["arch", "seed", "epoch"]).ngroups) if ds is not None else 0
    if out["shuffled_checkpoints"] == 180:
        ds = ds.rename(columns={"task": "dataset"})
        ds = annotate(wide(ds, "canonical").pipe(lambda w: w[[(a, l) not in EXTRA_LAYERS for a, l in zip(w.arch, w.layer)]]))
        assert set(ds.label_mode) == {"shuffled"}, set(ds.label_mode)
        cols = full.columns.intersection(dj.columns).intersection(ds.columns)
        both = pd.concat([full[full.dataset != "sleepedf_full"][cols], dj.assign(label_mode="true")[cols], ds[cols]], ignore_index=True)
        fin_s = ds[ds.epoch == ds.epoch.max()].groupby(["arch", "seed"]).val_acc.first()
        orig_s = full[(full.dataset == "sleepedf_full") & (full.label_mode == "shuffled")]
        fin_os = orig_s[orig_s.epoch == orig_s.epoch.max()].groupby(["arch", "seed"]).val_acc.first()
        acc_s = pd.concat({"true": fin(dj), "shuffled": fin_s, "shuffled_original": fin_os}, axis=1)
        out["shuffled_final_accuracy"] = {a: {k: float(g[k].mean()) for k in acc_s.columns} for a, g in acc_s.groupby(level="arch")}
        out["shuffled_min_seed_margin"] = float((acc_s["true"] - acc_s["shuffled"]).min())
        js = ds.merge(orig_s, on=["arch", "layer", "seed", "epoch"], suffixes=("", "_orig"))
        # anchored ODI is undefined (0/0) where every band response equals the zero-input response (constant layer output)
        out["shuffled_undefined_anchored"] = [f"{r.arch}/{r.layer}/seed{r.seed}/epoch{r.epoch}" for r in ds[ds.anchored_odi.isna()].itertuples()]
        out["shuffled_geometry_agreement"] = {c: float(stats.pearsonr(*js[[c, f"{c}_orig"]].dropna().to_numpy().T)[0])
                                              for c in ("raw_odi", "anchored_odi", "baseline")}
        lab = {}
        for scope, tasks in (("three_tasks", A.LABELLED_TASKS), ("four_tasks", A.TASKS)):
            sub = both[both.dataset.isin(tasks)]
            dl = A.endpoint_changes(sub)
            r = {}
            for col, name in (("anchored_odi", "anchored"), ("raw_odi", "raw")):
                lw = dl.pivot_table(index=A.KEY, columns="label_mode", values=col).dropna().groupby(level=[0, 1, 2]).mean()
                r[f"{name}_change_true_vs_shuffled"] = {
                    "layers": int(len(lw)), "sign_agreement": float((np.sign(lw["true"]) == np.sign(lw["shuffled"])).mean()),
                    "ratio": float((lw["true"] - lw["shuffled"]).abs().mean() / lw["true"].abs().mean())}
            per = sub.groupby(["dataset", "label_mode", "arch", "seed", "epoch", "final_epoch"]).anchored_odi.mean().reset_index()
            per = per[per.epoch == per.final_epoch]
            wd = per.pivot_table(index=["dataset", "arch", "seed"], columns="label_mode", values="anchored_odi").dropna()
            diff = wd["true"] - wd["shuffled"]
            r["label_control"] = {a: {"pairs": int(len(d)), "positive": int((d > 0).sum()),
                                      "sleep_mean": float(d.xs("sleepedf_full", level="dataset").mean())}
                                  for a, d in diff.groupby(level="arch")}
            r["opposite_by_label_mode_sleep"] = {m: float(g.opposite.mean()) for m, g in dl[dl.dataset == "sleepedf_full"].groupby("label_mode")}
            lab[scope] = r
        out["label_control_retrained_both"] = lab
    return out


# ---------------------------------------------------------------------------
# Part 11: shared initializations across tasks and seed-disjoint cross-task rules
# ---------------------------------------------------------------------------

def seed_disjoint_transfer(coup: pd.DataFrame, col: str, tasks: list[str]) -> pd.DataFrame:
    """analyses.transfer with one change: trajectories of seed s are predicted from training-task trajectories of other seeds."""
    rows = []
    coup = coup[coup.dataset.isin(tasks)]
    for held in tasks:
        for s in sorted(coup.seed.unique()):
            train = coup[(coup.dataset != held) & (coup.seed != s)]
            test = coup[(coup.dataset == held) & (coup.seed == s)].copy()
            means = train.groupby(["arch", "operation_group"])[col].agg(["mean", "size"])
            means = means[(means["size"] >= 3) & (means["mean"].abs() > 1e-12)]
            signs = np.sign(means["mean"])
            am = train.groupby("arch")[col].agg(["mean", "size"])
            asg = np.sign(am["mean"][am["mean"].abs() > 1e-12])
            majority = 1 if (train[col] > 0).mean() >= 0.5 else -1
            test["pred"] = [signs.get((a, g), np.nan) for a, g in zip(test.arch, test.operation_group)]
            test["pred_arch"] = [asg.get(a, np.nan) for a in test.arch]
            test = test.dropna(subset=["pred"])
            test["tax_correct"] = (np.sign(test[col]) == test.pred).astype(float)
            test["arch_correct"] = (np.sign(test[col]) == test.pred_arch).astype(float)
            test["maj_correct"] = (np.sign(test[col]) == majority).astype(float)
            rows.append(test)
    return pd.concat(rows, ignore_index=True)


def part_init(long: pd.DataFrame) -> dict:
    out = {}
    f = GPU / "init_check.json"
    if f.exists():
        out["init_check"] = json.loads(f.read_text())["summary"]
    data = revised(long)
    for label, frame in (("with_init", data), ("without_init", data[data.epoch > 0])):
        coup = A.coupling(frame)
        for col, name in (("r_raw", "raw"), ("r_anch", "anchored")):
            std = A.transfer(coup, col, A.TASKS)
            sd = seed_disjoint_transfer(coup, col, A.TASKS)
            out[f"{label}/{name}"] = {"standard_group": A.task_mean(std, "tax_correct"), "standard_majority": A.task_mean(std, "maj_correct"),
                                      "seed_disjoint_group": A.task_mean(sd, "tax_correct"), "seed_disjoint_arch": A.task_mean(sd, "arch_correct"),
                                      "seed_disjoint_majority": A.task_mean(sd, "maj_correct"), "n_standard": int(len(std)), "n_seed_disjoint": int(len(sd))}
    return out


# ---------------------------------------------------------------------------
# Part 12: true- vs shuffled-label change, per architecture
# ---------------------------------------------------------------------------

def part_labelcorr(long: pd.DataFrame) -> dict:
    data = revised(long)
    delta = A.endpoint_changes(data)
    out = {}
    for scope, tasks in (("three_tasks", A.LABELLED_TASKS), ("four_tasks", A.TASKS)):
        dl = delta[delta.dataset.isin(tasks)]
        res = {}
        for col in ("raw_odi", "anchored_odi"):
            lw = dl.pivot_table(index=A.KEY, columns="label_mode", values=col).dropna().groupby(level=[0, 1, 2]).mean().reset_index()
            x, y = lw["true"].to_numpy(), lw["shuffled"].to_numpy()
            slope, intercept = np.polyfit(x, y, 1)
            dm = lw.assign(xt=lw["true"] - lw.groupby("arch")["true"].transform("mean"),
                           ys=lw["shuffled"] - lw.groupby("arch")["shuffled"].transform("mean"))
            res[col] = {"layers": int(len(lw)), "pearson_pooled": float(stats.pearsonr(x, y)[0]), "slope_pooled": float(slope),
                        "intercept": float(intercept), "pearson_within_arch_demeaned": float(stats.pearsonr(dm.xt, dm.ys)[0]),
                        "by_arch": {a: {"n": int(len(g)), "pearson": float(stats.pearsonr(g["true"], g["shuffled"])[0]) if len(g) > 2 else None,
                                        "slope": float(np.polyfit(g["true"], g["shuffled"], 1)[0]) if len(g) > 2 else None,
                                        "sign_agreement": float((np.sign(g["true"]) == np.sign(g["shuffled"])).mean())}
                                    for a, g in lw.groupby("arch")}}
        # panel-c analogue: task x architecture means with between-seed SD (for error bars)
        per = data[data.dataset.isin(tasks)].groupby(["dataset", "label_mode", "arch", "seed", "epoch", "final_epoch"])[["raw_odi", "anchored_odi"]].mean().reset_index()
        per = per[per.epoch == per.final_epoch]
        panel = per.groupby(["dataset", "arch", "label_mode"]).agg(raw_mean=("raw_odi", "mean"), raw_sd=("raw_odi", "std"),
                                                                    anch_mean=("anchored_odi", "mean"), anch_sd=("anchored_odi", "std"), n=("seed", "nunique")).reset_index()
        panel.to_csv(OUT_CSV / f"gpu_label_panel_{scope}.csv", index=False)
        out[scope] = res
    return out


# ---------------------------------------------------------------------------
# Part 13: operation-group definition and reference for raw/anchored sign agreement
# ---------------------------------------------------------------------------

# Stage-based operation groups (supplementary table S3). The alternative grouping of
# results/taxonomy/architecture_taxonomy_layer_rows.csv places ShallowConvNet's classifier convolution
# (final_layer.conv_classifier, identical trajectory to logits) and its squaring stage with the linear-filtering stages,
# gives its logits a separate "log_power" group, and groups EEGNet's activation and first pooling layers separately.
REGROUP = {("shallowconvnet", "conv_time_spat"): "linear_filtering", ("shallowconvnet", "bnorm"): "linear_filtering",
           ("shallowconvnet", "conv_nonlin_exp"): "squaring", ("shallowconvnet", "pool"): "pooling_log",
           ("shallowconvnet", "pool_nonlin_exp"): "pooling_log", ("shallowconvnet", "final_layer.conv_classifier"): "classifier",
           ("shallowconvnet", "logits"): "classifier",
           ("eegnet", "elu_1"): "early_filtering", ("eegnet", "pool_1"): "early_filtering", ("eegnet", "elu_2"): "separable_body"}


def regroup(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["operation_group"] = [REGROUP.get((a, l), g) for a, l, g in zip(f.arch, f.layer, f.operation_group)]
    return f


def part_regroup(long: pd.DataFrame) -> dict:
    out = {"regroup_map": {f"{a}/{l}": g for (a, l), g in REGROUP.items()}}
    data = revised(long)
    for label, frame in (("with_init", data), ("without_init", data[data.epoch > 0])):
        coup = A.coupling(frame)
        for col, name in (("r_raw", "raw"), ("r_anch", "anchored")):
            for scheme, c in (("alternative", coup), ("stage_based", regroup(coup))):
                out[f"{label}/{name}/{scheme}"] = O.sign_rule_summary(c, col, A.TASKS)
    # all recorded layers, raw ODI, each distinct trajectory once
    all_layers = A.all_layer_table()
    keep, _ = O.duplicate_trajectories(all_layers)
    coup_all = A.coupling(all_layers, cols=(("raw_odi", "r_raw"),)).merge(keep, on=["dataset", "arch", "seed", "layer"])
    for scheme, c in (("alternative", coup_all), ("stage_based", regroup(coup_all))):
        out[f"with_init/raw_all_layers_dedup/{scheme}"] = O.sign_rule_summary(c, "r_raw", A.TASKS)
    # reference value for the raw/anchored coupling sign agreement: agreement expected from the two marginals, and kappa
    coup = A.coupling(data).reset_index(drop=True)
    for label, c in (("with_init", coup), ("without_init", A.coupling(data[data.epoch > 0]).reset_index(drop=True))):
        def kappa(f, w):
            p1, p2 = O.wmean(f.r_raw > 0, w), O.wmean(f.r_anch > 0, w)
            po = O.wmean(np.sign(f.r_raw) == np.sign(f.r_anch), w)
            pe = p1 * p2 + (1 - p1) * (1 - p2)
            return (po - pe) / (1 - pe)

        def expected(f, w):
            p1, p2 = O.wmean(f.r_raw > 0, w), O.wmean(f.r_anch > 0, w)
            return p1 * p2 + (1 - p1) * (1 - p2)
        out[f"agreement_reference/{label}"] = {"observed": O.boot(c, lambda f, w: O.wmean(np.sign(f.r_raw) == np.sign(f.r_anch), w)),
                                               "expected_from_marginals": O.boot(c, expected), "kappa": O.boot(c, kappa),
                                               "kappa_by_arch": {a: float(kappa(g, np.ones(len(g)))) for a, g in c.groupby("arch")},
                                               "n": int(len(c))}
    return out


# ---------------------------------------------------------------------------

def save(part: str, result: dict) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    allres = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    allres[part] = result
    OUT_JSON.write_text(json.dumps(allres, indent=1, default=float))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=("all", "reproduce", "partitions", "references", "logeps", "norms", "branches", "probes", "rotation", "e60", "disjoint", "init", "labelcorr", "regroup"))
    ap.add_argument("--refresh", action="store_true", help="re-read shards instead of the cached long table")
    args = ap.parse_args()
    long = load_long(args.refresh)
    parts = {"reproduce": part_reproduce, "partitions": part_partitions, "references": part_references,
             "logeps": part_logeps, "norms": part_norms, "branches": part_branches, "probes": part_probes, "rotation": part_rotation, "e60": part_e60, "disjoint": part_disjoint, "init": part_init, "labelcorr": part_labelcorr, "regroup": part_regroup}
    for name, fn in parts.items():
        if args.part in ("all", name):
            try:
                res = fn(long)
            except FileNotFoundError as err:  # training records and measurement logs are not distributed
                print(f"skipped part '{name}' (input not available: {err}); its entry in {OUT_JSON.name} is kept")
                continue
            save(name, res)
            print(f"saved part '{name}' to {OUT_JSON}")


if __name__ == "__main__":
    main()
