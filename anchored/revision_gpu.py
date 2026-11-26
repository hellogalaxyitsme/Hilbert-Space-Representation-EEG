"""Representative-layer measurements on saved checkpoints.

Forward passes only; no network is trained. For every checkpoint and representative
layer the script computes the canonical quantities (raw ODI, anchored ODI and the
signed baseline/cross/residual terms, with ``hsrg.audit_metrics``) on the fixed
held-out measurement windows, and adds:

  partitions  raw/anchored ODI for 2-Hz bins (4-40 Hz) and data-driven equal-power bands
  anchors     anchored ODI with low-amplitude references Phi(eta x), eta = 0.1, 0.01
  norms       ||b||, ||z_k||, ||r_k|| and sign structure of the features
  nulls       band-label (cross-window), channel-shuffle and circular time-shift nulls
  branches    per-branch and branch-normalized ODI at TSception concatenation layers
  log eps     ShallowConvNet SafeLog epsilon 1e-4, 1e-6 (trained), 1e-8, 1e-12

Subcommands:
  measure   --task {bci2a,sleepedf_full,seediv,p300} --label-mode {true,shuffled}
  probe     linear probes on the representative layers
  rotation  BCI IV-2a held-out-subject networks, final weights

Each checkpoint writes one CSV shard; existing shards are skipped (resumable).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pipelines"), str(ROOT / "anchored")]


def _alias_moabb_names() -> None:
    try:
        import moabb.datasets as datasets
    except ImportError:
        return

    def lookup(name: str):
        alternative = re.sub(r"^([A-Za-z]+)(\d{4})(\d{3})$", r"\1\2_\3", name)
        if alternative != name and hasattr(datasets, alternative):
            return getattr(datasets, alternative)
        raise AttributeError(name)

    datasets.__getattr__ = lookup


_alias_moabb_names()

from hsdd.synthetic import fft_band_components  # noqa: E402
from hsrg.audit_metrics import paired_band_metrics  # noqa: E402

FIXED_HOOKS = {
    "eegnet": ("conv_temporal", "bnorm_1", "conv_spatial", "conv_separable_depth", "bnorm_2", "pool_2", "logits"),
    "shallowconvnet": ("conv_time_spat", "bnorm", "conv_nonlin_exp", "pool", "pool_nonlin_exp", "logits"),
    "eegconformer": ("patch_embedding", "transformer.0", "transformer.2", "transformer.5", "fc", "logits"),
    "tsception": ("temporal_blocks.0", "temporal_blocks.2", "spatial_block_1", "spatial_block_2",
                  "batch_temporal_lay", "batch_spatial_lay", "dense_layer", "logits"),
    "atcnet": ("conv_block", "attention_blocks.0", "attention_blocks.4", "temporal_conv_nets.0",
               "temporal_conv_nets.4", "final_layer.4", "logits"),
}
EXTRA_HOOKS = {"tsception": ("temporal_blocks.1",)}  # shapes for branch segmentation only
CANONICAL = (("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0), ("gamma", 30.0, 45.0))
EPS = 1e-12
ANCHOR_SCALES = (0.1, 0.01)
LOG_EPS = (1e-4, 1e-8, 1e-12)  # 1e-6 is the trained value and is the canonical measurement
TASK_EPOCHS = {"bci2a": (0, 1, 2, 5, 10, 20, 30), "sleepedf_full": (0, 1, 2, 5, 10, 20),
               "seediv": (0, 1, 2, 5, 10, 20), "p300": (0, 1, 2, 5, 10, 20)}


# ---------------------------------------------------------------------------
# Band partitions (definitions identical to pipelines/run_bci2a_hsdd_sensitivity.py)
# ---------------------------------------------------------------------------

def narrow_2hz_bands(low: float = 4.0, high: float = 40.0):
    bands, start = [], low
    while start < high - 1e-9:
        stop = min(start + 2.0, high)
        bands.append((f"{start:g}_{stop:g}hz", start, stop))
        start = stop
    return tuple(bands)


def equal_power_bands(x: np.ndarray, sfreq: float, *, low: float = 1.0, high: float = 45.0, n_bands: int = 5):
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / sfreq)
    power = np.mean(np.abs(np.fft.rfft(x.astype(np.float64), axis=-1)) ** 2, axis=(0, 1))
    mask = (freqs >= low) & (freqs <= high)
    freq_sel, power_sel = freqs[mask], power[mask]
    cdf = np.cumsum(power_sel) / power_sel.sum()
    boundaries = [low]
    for q in np.linspace(0.0, 1.0, n_bands + 1)[1:-1]:
        idx = int(np.searchsorted(cdf, q, side="left"))
        boundaries.append(float(freq_sel[min(idx, len(freq_sel) - 1)]))
    boundaries.append(high)
    cleaned = [float(boundaries[0])]
    for value in boundaries[1:]:
        cleaned.append(max(float(value), cleaned[-1] + 0.5))
    cleaned[-1] = min(max(cleaned[-1], cleaned[-2] + 0.5), high)
    return tuple((f"ep{i}_{lo:g}_{hi:g}hz", lo, hi) for i, (lo, hi) in enumerate(zip(cleaned[:-1], cleaned[1:])))


def decompose(windows: np.ndarray, sfreq: float, bands) -> np.ndarray:
    """(W, C, T) -> (W, K, C, T) with the symmetric Fourier masks of fft_band_components."""
    return np.stack([fft_band_components(w, sfreq=sfreq, bands=bands)[0] for w in windows]).astype(np.float32)


# ---------------------------------------------------------------------------
# Data: the same window selection as the original measurement scripts (anchored/, pipelines/)
# ---------------------------------------------------------------------------

def report_path(project: Path, task: str, arch: str, mode: str, seed: int) -> Path:
    r = project / "reports"
    if task == "bci2a":
        return r / f"{arch}_bci2a_dynamics_{mode}{'' if seed == 41 else f'_seed{seed}'}.json"
    return r / f"{task}_{arch}_dynamics_{mode}_seed{seed}.json"


def checkpoint_dir(project: Path, task: str, arch: str, mode: str, seed: int) -> Path:
    r = project / "reports"
    if task == "bci2a":
        primary = r / f"{arch}_bci2a_dynamics_{mode}{'' if seed == 41 else f'_seed{seed}'}_checkpoints"
        # Seed 41 of EEGNet and ShallowConvNet was trained with the per-architecture scripts
        # (pipelines/train_{arch}_bci2a_dynamics.py), which save to reports/{arch}_dynamics_{mode}. The seed stored
        # in each checkpoint and the recomputed held-out accuracy identify these checkpoints.
        legacy = r / f"{arch}_dynamics_{mode}"
        if not primary.exists() and seed == 41 and arch in ("eegnet", "shallowconvnet") and legacy.exists():
            return legacy
        return primary
    return r / f"{task}_{arch}_dynamics_{mode}_seed{seed}_checkpoints"


class TaskData:
    """Held-out data per seed (for accuracy) and the fixed probe windows (for geometry)."""

    def __init__(self, task: str, project: Path, mode: str, seediv_audit_cache: Path | None = None):
        self.task, self.project, self.mode = task, project, mode
        # SEED-IV geometry used a separate one-window-per-trial cache (supplementary S2.1);
        # accuracy uses the training cache named in the checkpoint arguments.
        self.seediv_audit_cache = seediv_audit_cache
        self._val: dict[int, tuple] = {}
        self.windows = self.labels = self.sfreq = self.picked = None

    def val(self, seed: int, ckpt_args: dict):
        if seed not in self._val:
            self._val[seed] = self._load_val(seed, ckpt_args)
        return self._val[seed]

    def _load_val(self, seed: int, a: dict):
        if self.task in ("bci2a", "sleepedf_full"):
            import run_anchored_heldout as rah
            return rah.load_heldout(self.task, self.project, a, self.mode, seed, None, False)
        cache = Path(a["cache"])
        cache = cache if cache.is_absolute() else self.project / cache
        if self.task == "p300":
            from p300_utils import load_p300_cache
            d = load_p300_cache(cache, val_subjects=a.get("val_subjects", "9,10"), seed=seed,
                                max_train_per_class=a.get("max_train_per_class", 288), max_val_per_class=a.get("max_val_per_class", 72))
        else:
            from seediv_utils import load_seediv_cache
            d = load_seediv_cache(cache, val_subjects=a.get("val_subjects", "13,14,15"), seed=seed,
                                  max_train_per_class=a.get("max_train_per_class", 800), max_val_per_class=a.get("max_val_per_class", 200))
        return d["val_x"].astype(np.float32), d["val_y"].astype(np.int64), float(d["sfreq"])

    def select(self, ckpt_args: dict):
        """Fixed class-balanced windows, selected exactly as in the original measurement scripts."""
        if self.windows is not None:
            return
        if self.task in ("bci2a", "sleepedf_full"):
            ref_x, ref_y, sfreq = self.val(41, ckpt_args)
            per_class = 16 if self.task == "bci2a" else 13
            rng = np.random.default_rng(41)
            idx = []
            for label in sorted(set(ref_y.tolist())):
                idx.extend(rng.choice(np.flatnonzero(ref_y == label), per_class, replace=False).tolist())
            picked = np.asarray(sorted(idx))
            x, y = ref_x[picked], ref_y[picked]
        elif self.task == "p300":
            from p300_utils import load_p300_cache
            from run_p300_paired_audit import fixed_balanced
            cache = Path(ckpt_args["cache"])
            cache = cache if cache.is_absolute() else self.project / cache
            d = load_p300_cache(cache, val_subjects="9,10", seed=41, max_train_per_class=288, max_val_per_class=72)
            picked = fixed_balanced(d, 41)
            x, y, sfreq = d["val_x"][picked], d["val_y"][picked], float(d["sfreq"])
        else:
            from run_seediv_expanded_audit import cache_selection
            if self.seediv_audit_cache is None or not Path(self.seediv_audit_cache).exists():
                raise FileNotFoundError("SEED-IV geometry needs --seediv-audit-cache (seediv_audit_4s_onewindow.npz)")
            d, picked, x, _ = cache_selection(Path(self.seediv_audit_cache))
            y, sfreq = d["val_y"][picked], float(d["sfreq"])
        self.windows, self.labels, self.sfreq, self.picked = x.astype(np.float32), np.asarray(y), sfreq, np.asarray(picked)


def build_model(task: str, arch: str, n_chans: int, n_times: int, n_outputs: int, sfreq: float):
    if task == "sleepedf_full":
        from train_sleepedf_arch_layer_audit import arch_spec
        return arch_spec(arch, n_chans, n_times, n_outputs=n_outputs)
    from train_bci2a_arch_layer_audit import arch_spec
    return arch_spec(arch, n_chans, n_times, n_outputs=n_outputs, sfreq=sfreq)


# ---------------------------------------------------------------------------
# Capture and metrics
# ---------------------------------------------------------------------------

class GpuCapture:
    """Forward hooks that keep flattened float32 outputs on the device."""

    def __init__(self, model: torch.nn.Module, names: tuple[str, ...]):
        self.model, self.names, self.out, self.shapes = model, names, {}, {}
        modules = dict(model.named_modules())
        self.handles = [modules[n].register_forward_hook(self._hook(n)) for n in names if n != "logits"]

    def _hook(self, name):
        def hook(_m, _i, output):
            self.shapes[name] = tuple(output.shape[1:])
            self.out[name] = output.detach().reshape(output.shape[0], -1)
        return hook

    @torch.no_grad()
    def __call__(self, x: np.ndarray, device: torch.device, chunk: int = 96) -> dict[str, torch.Tensor]:
        parts: dict[str, list] = {}
        for start in range(0, len(x), chunk):
            self.out = {}
            logits = self.model(torch.from_numpy(np.ascontiguousarray(x[start:start + chunk])).to(device))
            self.out["logits"] = logits.detach().reshape(logits.shape[0], -1)
            self.shapes["logits"] = tuple(logits.shape[1:])
            for k, v in self.out.items():
                parts.setdefault(k, []).append(v)
        return {k: torch.cat(v, 0) for k, v in parts.items()}

    def close(self):
        for h in self.handles:
            h.remove()


def pair_odi(v: torch.Tensor, active_rule: bool) -> np.ndarray:
    """Per-window mean absolute cosine over band pairs; v is (W, K, D) float64.

    active_rule=False: raw convention (norms floored at EPS, every pair counted).
    active_rule=True: anchored convention (pairs of bands with norm > EPS; NaN if none).
    """
    n = v.norm(dim=-1)
    g = v @ v.transpose(1, 2)
    nf = n.clamp_min(EPS)
    cos = (g / (nf[:, :, None] * nf[:, None, :])).abs()
    k = v.shape[1]
    off = ~torch.eye(k, dtype=torch.bool, device=v.device)
    if not active_rule:
        return (cos[:, off].mean(dim=1)).cpu().numpy()
    act = n > EPS
    mask = (act[:, :, None] & act[:, None, :]) & off
    num = (cos * mask).sum(dim=(1, 2))
    cnt = mask.sum(dim=(1, 2))
    out = torch.where(cnt > 0, num / cnt.clamp_min(1), torch.full_like(num, float("nan")))
    return out.cpu().numpy()


def cross_window_null(r: torch.Tensor) -> tuple[float, float]:
    """Mean |cos| between responses of different windows: different bands, and the same band."""
    w, k, d = r.shape
    flat = r.reshape(w * k, d)
    n = flat.norm(dim=1).clamp_min(EPS)
    cos = ((flat @ flat.T) / (n[:, None] * n[None, :])).abs()
    win = torch.arange(w, device=r.device).repeat_interleave(k)
    band = torch.arange(k, device=r.device).repeat(w)
    other = win[:, None] != win[None, :]
    diff_band = other & (band[:, None] != band[None, :])
    same_band = other & (band[:, None] == band[None, :])
    return float(cos[diff_band].mean()), float(cos[same_band].mean())


def segments(arch: str, layer: str, shapes: dict) -> list[np.ndarray] | None:
    """Flattened index sets of the branches concatenated at a TSception layer."""
    if arch != "tsception" or layer not in ("batch_temporal_lay", "batch_spatial_lay"):
        return None
    full = shapes[layer]  # (F, H, T)
    idx = np.arange(int(np.prod(full))).reshape(full)
    if layer == "batch_temporal_lay":  # torch.cat over the last (time) axis
        widths = [shapes[f"temporal_blocks.{i}"][-1] for i in range(3)]
        bounds = np.cumsum([0] + widths)
        if bounds[-1] != full[-1]:
            raise ValueError(f"temporal branch widths {widths} do not sum to {full}")
        return [idx[..., a:b].reshape(-1) for a, b in zip(bounds[:-1], bounds[1:])]
    heights = [shapes["spatial_block_1"][1], shapes["spatial_block_2"][1]]  # torch.cat over dim 2
    bounds = np.cumsum([0] + heights)
    if bounds[-1] != full[1]:
        raise ValueError(f"spatial branch heights {heights} do not sum to {full}")
    return [idx[:, a:b, :].reshape(-1) for a, b in zip(bounds[:-1], bounds[1:])]


def branch_normalized(v: torch.Tensor, segs: list[np.ndarray], active_rule: bool) -> np.ndarray:
    parts = []
    for s in segs:
        p = v[:, :, torch.as_tensor(s, device=v.device)]
        parts.append(p / p.norm(dim=-1, keepdim=True).clamp_min(EPS))
    return pair_odi(torch.cat(parts, dim=-1), active_rule)


def set_log_eps(model, value: float) -> float:
    mod = dict(model.named_modules())["pool_nonlin_exp"]
    attr = "epsilon" if hasattr(mod, "epsilon") else "eps"
    old = getattr(mod, attr)
    setattr(mod, attr, value)
    return old


def measure_checkpoint(model, arch, names, td: TaskData, device, prefix: dict, schemes: dict, batch_windows: int = 8) -> list[dict]:
    """All variants for one checkpoint, accumulated over batches of windows."""
    hooks = tuple(names) + EXTRA_HOOKS.get(arch, ())
    cap = GpuCapture(model, tuple(h for h in hooks if h != "logits") + ("logits",))
    W = len(td.windows)
    acc: dict[tuple, list] = {}

    def add(key, values):
        acc.setdefault(key, []).extend(np.atleast_1d(values).tolist())

    rng_perm = np.random.default_rng(20261125)
    perms = [[rng_perm.permutation(td.windows.shape[1]) for _ in range(5)] for _ in range(W)]
    shifts = rng_perm.integers(0, td.windows.shape[2], size=(W, 5))
    try:
        for start in range(0, W, batch_windows):
            sl = slice(start, min(start + batch_windows, W))
            xw = td.windows[sl]
            w = len(xw)
            comp = schemes["canonical"][sl]
            inputs = {"canonical": comp.reshape((-1,) + comp.shape[2:])}
            for sname in ("narrow_2hz", "equal_power"):
                c = schemes[sname][sl]
                inputs[sname] = c.reshape((-1,) + c.shape[2:])
            for eta in ANCHOR_SCALES:
                inputs[f"scaled_{eta}"] = (eta * xw).astype(np.float32)
            chs = np.stack([np.stack([comp[i, k][perms[start + i][k]] for k in range(5)]) for i in range(w)])
            inputs["null_channel_shuffle"] = chs.reshape((-1,) + chs.shape[2:])
            tsh = np.stack([np.stack([np.roll(comp[i, k], int(shifts[start + i, k]), axis=-1) for k in range(5)]) for i in range(w)])
            inputs["null_time_shift"] = tsh.reshape((-1,) + tsh.shape[2:])
            zero = np.zeros((1,) + comp.shape[2:], np.float32)

            # Canonical responses and the zero-input response stay on the device for the whole batch;
            # every other input family is captured, reduced to scalars and released in turn.
            canon = cap(inputs["canonical"], device)
            base = cap(zero, device)
            shapes = dict(cap.shapes)
            for family in ("narrow_2hz", "equal_power", *[f"scaled_{e}" for e in ANCHOR_SCALES],
                           "null_channel_shuffle", "null_time_shift"):
                fam = cap(inputs[family], device)
                for name in names:
                    b = base[name].double().reshape(1, -1)
                    bn = float(b.norm())
                    if family in ("narrow_2hz", "equal_power"):
                        k = schemes[family].shape[1]
                        zs = fam[name].double().reshape(w, k, -1)
                        add((name, family, "raw_odi"), pair_odi(zs, False))
                        add((name, family, "anchored_odi"), pair_odi(zs - b, True))
                        nz = zs.norm(dim=-1).clamp_min(EPS)
                        off = ~torch.eye(k, dtype=torch.bool, device=zs.device)
                        add((name, family, "baseline"), (float((b * b).sum()) / (nz[:, :, None] * nz[:, None, :]))[:, off].mean(dim=1).cpu().numpy())
                    elif family.startswith("scaled_"):
                        z = canon[name].double().reshape(w, 5, -1)
                        a = fam[name].double()
                        tag = "anchor_" + family
                        add((name, tag, "anchored_odi"), pair_odi(z - a[:, None, :], True))
                        add((name, tag, "anchor_distance_to_zero"), ((a - b).norm(dim=1) / max(bn, EPS)).cpu().numpy())
                    else:
                        zn_ = fam[name].double().reshape(w, 5, -1)
                        add((name, family, "raw_odi"), pair_odi(zn_, False))
                        add((name, family, "anchored_odi"), pair_odi(zn_ - b, True))
                del fam
            for name in names:
                z = canon[name].double().reshape(w, 5, -1)
                b = base[name].double().reshape(1, -1)
                r = z - b
                # canonical, with the reference estimator of hsrg.audit_metrics (numpy, float64)
                for m in paired_band_metrics(z.cpu().numpy(), b[0].cpu().numpy(), eps=EPS):
                    for col, src in (("raw_odi", "raw_odi"), ("anchored_odi", "anchored_odi"), ("baseline", "baseline_sq_over_raw_den"),
                                     ("cross", "cross_over_raw_den"), ("residual", "residual_over_raw_den"),
                                     ("decomposition_error", "decomposition_max_abs_error")):
                        add((name, "canonical", col), m[src])
                # self-check of the torch estimator against the reference estimator
                add((name, "canonical", "torch_raw_odi"), pair_odi(z, False))
                add((name, "canonical", "torch_anchored_odi"), pair_odi(r, True))
                # norms and sign structure
                bn = float(b.norm())
                zn, rn = z.norm(dim=-1), r.norm(dim=-1)
                add((name, "canonical", "b_norm"), bn)
                add((name, "canonical", "z_norm_mean"), zn.mean(dim=1).cpu().numpy())
                add((name, "canonical", "r_norm_mean"), rn.mean(dim=1).cpu().numpy())
                add((name, "canonical", "r_over_b_median"), (rn / max(bn, EPS)).median(dim=1).values.cpu().numpy())
                add((name, "canonical", "r_over_b_min"), (rn / max(bn, EPS)).min(dim=1).values.cpu().numpy())
                add((name, "canonical", "frac_nonneg_z"), (z >= 0).double().mean(dim=(1, 2)).cpu().numpy())
                add((name, "canonical", "frac_nonneg_r"), (r >= 0).double().mean(dim=(1, 2)).cpu().numpy())
                add((name, "canonical", "z_min"), float(z.min()))
                # band-label (cross-window) null
                if w > 1:
                    dband, sband = cross_window_null(r)
                    add((name, "null_cross_window", "anchored_odi"), dband)
                    add((name, "null_cross_window_same_band", "anchored_odi"), sband)
                    dband_raw, _ = cross_window_null(z)
                    add((name, "null_cross_window", "raw_odi"), dband_raw)
                # branches
                segs = segments(arch, name, shapes)
                if segs is not None:
                    for i, s in enumerate(segs):
                        idx = torch.as_tensor(s, device=z.device)
                        add((name, f"branch_{i}", "raw_odi"), pair_odi(z[:, :, idx], False))
                        add((name, f"branch_{i}", "anchored_odi"), pair_odi(r[:, :, idx], True))
                        add((name, f"branch_{i}", "norm_share"), (z[:, :, idx].norm(dim=-1) ** 2 / (zn ** 2).clamp_min(EPS)).mean(dim=1).cpu().numpy())
                    add((name, "branch_normalized", "raw_odi"), branch_normalized(z, segs, False))
                    add((name, "branch_normalized", "anchored_odi"), branch_normalized(r, segs, True))
            # ShallowConvNet logarithm floor
            if arch == "shallowconvnet":
                pool_z = canon["pool"].reshape(w, 5, -1)
                pool_b = base["pool"].reshape(-1)
                for value in (1e-4, 1e-6, 1e-8, 1e-12):
                    add(("pool", f"log_eps_{value:g}", "frac_band_inputs_below_eps"), (pool_z < value).double().mean(dim=(1, 2)).cpu().numpy())
                    add(("pool", f"log_eps_{value:g}", "frac_zero_input_below_eps"), float((pool_b < value).double().mean()))
                for value in LOG_EPS:
                    old = set_log_eps(model, value)
                    try:
                        o = cap(inputs["canonical"], device)
                        bb = cap(zero, device)
                    finally:
                        set_log_eps(model, old)
                    for name in ("pool_nonlin_exp", "logits"):
                        z = o[name].double().reshape(w, 5, -1)
                        b = bb[name].double().reshape(-1)
                        for m in paired_band_metrics(z.cpu().numpy(), b.cpu().numpy(), eps=EPS):
                            add((name, f"log_eps_{value:g}", "raw_odi"), m["raw_odi"])
                            add((name, f"log_eps_{value:g}", "anchored_odi"), m["anchored_odi"])
                            add((name, f"log_eps_{value:g}", "baseline"), m["baseline_sq_over_raw_den"])
    finally:
        cap.close()

    rows = []
    for (layer, variant, metric), values in acc.items():
        arr = np.asarray(values, dtype=float)
        rows.append({**prefix, "layer": layer, "variant": variant, "metric": metric,
                     "value": float(np.nanmean(arr)) if arr.size else float("nan"),
                     "n": int(np.isfinite(arr).sum())})
    return rows


def accuracy(model, x, y, device, batch=64) -> float:
    correct = 0
    with torch.no_grad():
        for s in range(0, len(x), batch):
            correct += int((model(torch.from_numpy(x[s:s + batch]).to(device)).argmax(1).cpu().numpy() == y[s:s + batch]).sum())
    return correct / len(x)


def precision_flip_ok(model, x, y, acc: float, rec: float, batch=256):
    """Decide whether a recorded-vs-recomputed accuracy gap is floating-point near-tie noise.

    Accept only if (i) a float64 CPU evaluation reproduces the recomputed float32 accuracy exactly and
    (ii) the number of windows separating recorded and recomputed accuracy is <= the number of windows whose
    top-2 logit margin (float64) is below 1e-3. Accuracy recorded during training used TF32 and nondeterministic
    kernels, which can flip the argmax on such near-ties (for example Sleep-EDF ATCNet seed 41, epoch 0)."""
    ref = copy.deepcopy(model).cpu().double().eval()
    logits = []
    with torch.no_grad():
        for s in range(0, len(x), batch):
            logits.append(ref(torch.from_numpy(x[s:s + batch]).double()).numpy())
    logits = np.concatenate(logits)
    acc64 = float((logits.argmax(1) == y).mean())
    srt = np.sort(logits, 1)
    near_ties = int(((srt[:, -1] - srt[:, -2]) < 1e-3).sum())
    gap = int(round(abs(acc - rec) * len(y)))
    ok = int(round(acc64 * len(y))) == int(round(acc * len(y))) and gap <= near_ties
    return ok, {"acc_f64": acc64, "near_ties_1e-3": near_ties, "window_gap": gap}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as h:
        fields = list(dict.fromkeys(k for r in rows for k in r))  # union of keys (precision-check rows add columns)
        w = csv.DictWriter(h, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_measure(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.training_tag and args.out.resolve() == (ROOT / "revision_outputs").resolve():
        raise SystemExit("--training-tag needs its own --out directory")
    out = args.out / f"{args.task}_{args.label_mode}"
    td = TaskData(args.task, args.project, args.label_mode, args.seediv_audit_cache)
    archs = [a for a in args.archs.split(",") if a]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    epochs = [int(e) for e in args.epochs.split(",")] if args.epochs else TASK_EPOCHS[args.task]
    schemes = None
    checks, missing = [], []
    started = time.time()
    done = 0
    for arch in archs:
        if args.task == "p300" and arch == "atcnet":
            continue
        for seed in seeds:
            if args.training_tag:
                stem = ROOT / "revision_outputs" / "training" / f"{arch}_{args.task}_{args.training_tag}_{args.label_mode}_seed{seed}"
                cdir, report = Path(f"{stem}_checkpoints"), Path(f"{stem}.json")
            else:
                cdir = checkpoint_dir(args.project, args.task, arch, args.label_mode, seed)
                report = report_path(args.project, args.task, arch, args.label_mode, seed)
            if not cdir.exists() or not report.exists():
                missing.append({"arch": arch, "seed": seed, "epoch": -1, "reason": "no checkpoint directory or report"})
                continue
            recorded = {int(a["epoch"]): float(a["val_acc"]) for a in json.loads(report.read_text(encoding="utf-8"))["audits"]}
            for epoch in epochs:
                shard = out / "shards" / f"{arch}_seed{seed}_epoch{epoch:03d}.csv"
                if shard.exists() and not args.overwrite:
                    continue
                ckpt_path = cdir / f"{arch}_{args.label_mode}_epoch_{epoch:03d}.pt"
                if not ckpt_path.exists():
                    missing.append({"arch": arch, "seed": seed, "epoch": epoch, "reason": "checkpoint missing"})
                    continue
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                cargs = ckpt.get("args", {})
                if int(cargs.get("seed", seed)) != seed:
                    raise ValueError(f"{ckpt_path}: seed {cargs.get('seed')} != {seed}")
                td.select(cargs)
                if schemes is None:
                    schemes = {"canonical": decompose(td.windows, td.sfreq, CANONICAL),
                               "narrow_2hz": decompose(td.windows, td.sfreq, narrow_2hz_bands()),
                               "equal_power": decompose(td.windows, td.sfreq, equal_power_bands(td.windows, td.sfreq))}
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "selection.json").write_text(json.dumps({
                        "task": args.task, "n_windows": int(len(td.windows)), "picked": td.picked.tolist(),
                        "labels": td.labels.tolist(), "sfreq": td.sfreq,
                        "equal_power_bands": [list(b) for b in equal_power_bands(td.windows, td.sfreq)],
                        "narrow_2hz_bands": [list(b) for b in narrow_2hz_bands()]}, indent=2), encoding="utf-8")
                val_x, val_y, sfreq = td.val(seed, cargs)
                model, layers, _ = build_model(args.task, arch, val_x.shape[1], val_x.shape[2], int(len(np.unique(val_y))), sfreq)
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                model.to(device).eval()
                acc = accuracy(model, val_x, val_y, device)
                rec = recorded.get(epoch, float("nan"))
                check = {"arch": arch, "seed": seed, "epoch": epoch, "recorded": rec, "recomputed": acc}
                if abs(acc - rec) > 1.5 / len(val_y):
                    ok, info = precision_flip_ok(model, val_x, val_y, acc, rec)
                    check.update(info, precision_flip=ok)
                    print(f"precision check {arch} seed {seed} epoch {epoch}: {acc} vs {rec} -> {info} ok={ok}", flush=True)
                    if not ok:
                        raise AssertionError(f"accuracy mismatch {arch} seed {seed} epoch {epoch}: {acc} vs {rec} {info}")
                checks.append(check)
                names = tuple(n for n in FIXED_HOOKS[arch] if n in layers or n == "logits")
                prefix = {"task": args.task, "label_mode": args.label_mode, "arch": arch, "seed": seed, "epoch": epoch, "val_acc": rec}
                rows = measure_checkpoint(model, arch, names, td, device, prefix, schemes, args.batch_windows)
                write_csv(shard, rows)
                done += 1
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"{args.task} {args.label_mode} {arch} seed={seed} epoch={epoch} acc={acc:.4f}/{rec:.4f} "
                      f"{time.time() - started:.0f}s", flush=True)
                if args.limit and done >= args.limit:
                    break
            if args.limit and done >= args.limit:
                break
        if args.limit and done >= args.limit:
            break
    out.mkdir(parents=True, exist_ok=True)
    if checks:
        write_csv(out / f"accuracy_checks_{int(time.time())}.csv", checks)
    if missing:
        write_csv(out / f"missing_{int(time.time())}.csv", missing)
    print(f"done: {done} checkpoints, {len(missing)} missing, {time.time() - started:.0f}s", flush=True)


def random_projection(dim: int, k: int, device) -> torch.Tensor | None:
    if dim <= k:
        return None
    g = torch.Generator(device="cpu").manual_seed(1000 + dim)
    return (torch.randn(dim, k, generator=g, dtype=torch.float32) / np.sqrt(k)).to(device)


def cmd_probe(args) -> None:
    """Band-identity and per-band class probes on anchored band responses (true labels)."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mode = args.label_mode  # networks to probe; the probe pool and its labels are always the true held-out labels
    out = args.out / (f"probe_{args.task}" if mode == "true" else f"probe_{args.task}_{mode}")
    td = TaskData(args.task, args.project, "true")
    started, done = time.time(), 0
    sel = None

    def lda():
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")

    def cv_score(x, y, splitter, groups=None):
        pred = np.empty_like(y)
        for tr, te in splitter.split(x, y, groups):
            pred[te] = lda().fit(x[tr], y[tr]).predict(x[te])
        return float(balanced_accuracy_score(y, pred))

    for arch in [a for a in args.archs.split(",") if a]:
        if args.task == "p300" and arch == "atcnet":
            continue
        for seed in [int(s) for s in args.seeds.split(",") if s]:
            cdir = checkpoint_dir(args.project, args.task, arch, mode, seed)
            if not cdir.exists():
                continue
            for epoch in TASK_EPOCHS[args.task]:
                shard = out / "shards" / f"{arch}_seed{seed}_epoch{epoch:03d}.csv"
                ckpt_path = cdir / f"{arch}_{mode}_epoch_{epoch:03d}.pt"
                if (shard.exists() and not args.overwrite) or not ckpt_path.exists():
                    continue
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                cargs = ckpt.get("args", {})
                val_x, val_y, sfreq = td.val(41, cargs)  # one fixed probe pool for every network
                if sel is None:
                    rng = np.random.default_rng(2027)
                    idx = []
                    for label in sorted(set(val_y.tolist())):
                        ids = np.flatnonzero(val_y == label)
                        idx.extend(rng.choice(ids, min(args.per_class, len(ids)), replace=False).tolist())
                    sel = np.asarray(sorted(idx))
                    px, py = val_x[sel], val_y[sel]
                    comps = decompose(px, sfreq, CANONICAL)
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "selection.json").write_text(json.dumps({"task": args.task, "indices": sel.tolist(), "labels": py.tolist(),
                                                                    "rng": "default_rng(2027)", "per_class": args.per_class}), encoding="utf-8")
                model, layers, _ = build_model(args.task, arch, val_x.shape[1], val_x.shape[2], int(len(np.unique(val_y))), sfreq)
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                model.to(device).eval()
                names = tuple(n for n in FIXED_HOOKS[arch] if n in layers or n == "logits")
                cap = GpuCapture(model, tuple(n for n in names if n != "logits") + ("logits",))
                n = len(px)
                feats: dict[str, list] = {nm: [] for nm in names}
                fulls: dict[str, list] = {nm: [] for nm in names}
                try:
                    z0 = cap(np.zeros((1,) + px.shape[1:], np.float32), device)
                    projs = {nm: random_projection(z0[nm].shape[-1], args.dim, device) for nm in names}
                    for s in range(0, n, 32):  # chunked: anchor and project before leaving the device
                        c = comps[s:s + 32]
                        zb = cap(c.reshape((-1,) + c.shape[2:]), device)
                        zf = cap(px[s:s + 32], device)
                        for nm in names:
                            r = zb[nm].reshape(len(c), 5, -1) - z0[nm].reshape(1, 1, -1)
                            f = zf[nm] - z0[nm].reshape(1, -1)
                            if projs[nm] is not None:
                                r, f = r @ projs[nm], f @ projs[nm]
                            feats[nm].append(r.double().cpu().numpy())
                            fulls[nm].append(f.double().cpu().numpy())
                        del zb, zf
                finally:
                    cap.close()
                rows = []
                for name in names:
                    r, full = np.concatenate(feats[name]), np.concatenate(fulls[name])
                    xb = r.reshape(n * 5, -1)
                    yb = np.tile(np.arange(5), n)
                    gb = np.repeat(np.arange(n), 5)
                    band_probe = cv_score(xb, yb, GroupKFold(5), gb)
                    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
                    per_band = [cv_score(r[:, k], py, skf) for k in range(5)]
                    full_probe = cv_score(full, py, skf)
                    rows.append({"task": args.task, "label_mode": mode, "arch": arch, "seed": seed, "epoch": epoch, "layer": name,
                                 "n_windows": n, "dim": int(r.shape[-1]), "band_probe": band_probe,
                                 "label_probe_band_mean": float(np.mean(per_band)),
                                 **{f"label_probe_band{k}": per_band[k] for k in range(5)},
                                 "label_probe_full": full_probe})
                write_csv(shard, rows)
                done += 1
                del model
                torch.cuda.empty_cache()
                print(f"probe {args.task} {arch} seed={seed} epoch={epoch} {time.time() - started:.0f}s", flush=True)
                if args.limit and done >= args.limit:
                    return


def cmd_rotation(args) -> None:
    """Canonical raw/anchored ODI of the rotated held-out-subject networks (final weights)."""
    from run_bci2a_rotated_subject_audit import make_rotated_split
    from train_eegnet_bci2a_layer_audit import load_bci2a

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rdir = args.project / "reports" / "bci2a_rotated_subject"
    out = args.out / "rotation"
    data = None
    started = time.time()
    for path in sorted(rdir.glob("*.pt")):
        arch, subject, mode, seed = re.match(r"(\w+?)_(A\d\d)_(true|shuffled)_seed(\d+)\.pt", path.name).groups()
        shard = out / "shards" / f"{path.stem}.csv"
        if shard.exists() and not args.overwrite:
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        a = ckpt["args"]
        if data is None:
            data = load_bci2a(Path(a["root"]), tmin=a["tmin"], tmax=a["tmax"])
        _, _, val_x, val_y, *_ = make_rotated_split(data, heldout_subject=subject, label_mode=mode, seed=int(seed))
        val_x, val_y = val_x.astype(np.float32), val_y.astype(np.int64)
        rng = np.random.default_rng(41)
        idx = sorted(sum([rng.choice(np.flatnonzero(val_y == c), 16, replace=False).tolist() for c in sorted(set(val_y.tolist()))], []))
        td = TaskData("bci2a", args.project, mode)
        td.windows, td.labels, td.sfreq, td.picked = val_x[idx], val_y[idx], 1.0 / data["dt"], np.asarray(idx)
        comps = decompose(td.windows, td.sfreq, CANONICAL)
        model, layers, _ = build_model("bci2a", arch, val_x.shape[1], val_x.shape[2], 4, td.sfreq)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.to(device).eval()
        acc = accuracy(model, val_x, val_y, device)
        hist = ckpt["history"]
        names = tuple(n for n in FIXED_HOOKS[arch] if n in layers or n == "logits")
        cap = GpuCapture(model, tuple(n for n in names if n != "logits") + ("logits",))
        rows = []
        try:
            for s in range(0, len(comps), 8):
                c = comps[s:s + 8]
                zb = cap(c.reshape((-1,) + c.shape[2:]), device)
                z0 = cap(np.zeros((1,) + c.shape[2:], np.float32), device)
                for name in names:
                    for m in paired_band_metrics(zb[name].double().reshape(len(c), 5, -1).cpu().numpy(),
                                                 z0[name].double().reshape(-1).cpu().numpy(), eps=EPS):
                        rows.append((name, m["raw_odi"], m["anchored_odi"], m["baseline_sq_over_raw_den"]))
        finally:
            cap.close()
        agg = {}
        for name, raw, anc, base in rows:
            agg.setdefault(name, []).append((raw, anc, base))
        recs = [{"arch": arch, "subject": subject, "label_mode": mode, "seed": int(seed), "layer": name,
                 "raw_odi": float(np.mean([v[0] for v in vals])), "anchored_odi": float(np.nanmean([v[1] for v in vals])),
                 "baseline": float(np.mean([v[2] for v in vals])), "final_acc_recomputed": acc,
                 "final_acc_history": float(hist[-1]["val_acc"]), "best_acc_history": float(max(h["val_acc"] for h in hist)),
                 "best_epoch": int(max(hist, key=lambda h: h["val_acc"])["epoch"]), "n_epochs": len(hist)}
                for name, vals in agg.items()]
        write_csv(shard, recs)
        del model
        torch.cuda.empty_cache()
        print(f"rotation {path.stem} acc={acc:.3f} hist_final={hist[-1]['val_acc']:.3f} {time.time() - started:.0f}s", flush=True)
        if abs(acc - float(hist[-1]["val_acc"])) > 1.5 / len(val_y):
            raise AssertionError(f"{path.name}: recomputed final accuracy {acc} != history {hist[-1]['val_acc']}")
        if args.limit and len(list((out / "shards").glob("*.csv"))) >= args.limit:
            return


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("measure", "probe", "rotation"):
        s = sub.add_parser(name)
        s.add_argument("--project", type=Path, required=True,
                       help="project folder holding the training reports and saved checkpoints (reports/...)")
        s.add_argument("--out", type=Path, default=ROOT / "revision_outputs")
        s.add_argument("--archs", default="eegnet,shallowconvnet,eegconformer,tsception,atcnet")
        s.add_argument("--seeds", default="41,42,43,44,45,46")
        s.add_argument("--overwrite", action="store_true")
        s.add_argument("--limit", type=int, default=0)
        if name in ("measure", "probe"):
            s.add_argument("--task", choices=tuple(TASK_EPOCHS), required=True)
        if name == "measure":
            s.add_argument("--label-mode", choices=("true", "shuffled"), required=True)
            s.add_argument("--seediv-audit-cache", type=Path,
                           default=ROOT / "revision_outputs" / "prepared" / "seediv_audit_4s_onewindow.npz")
            s.add_argument("--epochs", default="")
            s.add_argument("--training-tag", default="",
                           help="measure retraining runs ROOT/revision_outputs/training/{arch}_{task}_{tag}_{mode}_seed{s}"
                                " (use a separate --out so shard names cannot collide with those of the original networks)")
            s.add_argument("--batch-windows", type=int, default=8)
        if name == "probe":
            s.add_argument("--per-class", type=int, default=64)
            s.add_argument("--dim", type=int, default=256)
            if not any(a.dest == "label_mode" for a in s._actions):
                s.add_argument("--label-mode", choices=("true", "shuffled"), default="true")
    args = p.parse_args()
    {"measure": cmd_measure, "probe": cmd_probe, "rotation": cmd_rotation}[args.cmd](args)


if __name__ == "__main__":
    main()
