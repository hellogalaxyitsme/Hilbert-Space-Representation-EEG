# Hilbert-Space Representation Geometry in EEG Neural Networks

Analysis code and compact numerical results for studying how the layers of EEG neural networks transform disjoint spectral components. Each EEG epoch is split into orthogonal Fourier bands, each band is passed through a trained network, and the geometry of the layer responses is summarized with the orthogonality distortion index (ODI), the mean absolute cosine between band responses.

The code provides:

- raw ODI, computed from band responses directly, and anchored ODI, computed after subtracting each layer's response to an all-zero input;
- the signed decomposition of the raw cosine into baseline, cross and residual terms;
- the analytic Gaussian dimension reference, $\alpha_d = \Gamma(d/2) / (\sqrt{\pi}\,\Gamma((d+1)/2))$;
- training and measurement pipelines for EEGNet, ShallowConvNet, EEG-Conformer, TSception and ATCNet on BCI Competition IV-2a, Sleep-EDF, SEED-IV and BNCI2014-009 (P300);
- label-control, cross-task prediction (operation-group, architecture-only and majority rules), representation-similarity and regularization analyses;
- permutation nulls, alternative band partitions, low-amplitude anchors, branch analyses, linear probes and participant-disjoint retraining.

## Installation

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

`environment.yml` and `environment_validated_freeze.txt` describe the tested environment.

## Repository layout

| Path | Contents |
|---|---|
| `hsrg/` | ODI estimators (`geometry.py`), the paired raw/anchored estimator with the signed decomposition (`audit_metrics.py`), feature capture and synthetic checks |
| `hsdd/` | Band decomposition utilities (`hsdd` is the earlier package name, kept for compatibility) |
| `pipelines/` | Training and measurement pipelines for each dataset and architecture |
| `anchored/` | Raw and zero-anchored measurements at representative layers, and the derived statistics |
| `scripts/` | Reproduction of compact summaries (cross-task prediction, Gaussian reference, regularizer) |
| `results/` | Compact numerical results; `results/anchored/` holds the representative-layer measurements |
| `tests/` | Unit tests, including numerical checks of the baseline bound and its symmetric counterpart |

## Zero-anchored band geometry

The representative-layer measurements evaluate six to eight fixed layers per architecture on a fixed class-balanced set of held-out windows, at initialization and after each saved training epoch, for networks trained with true and with shuffled labels from the same initialization.

```bash
# Measurements (require the prepared datasets and trained model parameters, which are not distributed)
python anchored/run_p300_label_control.py --cache path/to/p300.npz --reports path/to/reports \
    --label-mode true --out results/anchored/p300_true
python anchored/run_anchored_heldout.py --dataset bci2a --project path/to/project \
    --bci-root path/to/bci_iv_2a_fif --label-mode true --out results/anchored/bci2a_true
python anchored/run_anchored_heldout.py --dataset sleepedf_full --project path/to/project \
    --label-mode true --out results/anchored/sleepedf_full_true
# (repeat with --label-mode shuffled)

# Derived statistics from the included measurements (no EEG data or model parameters needed)
python anchored/analyses.py
```

`anchored/analyses.py` reads the measurements in `results/anchored/` and `results/seediv/`, writes summary statistics to `results/anchored/statistics.json` and derived tables to `outputs/anchored/`. It computes:

- baseline terms by architecture and task;
- the direction comparison between raw and anchored ODI, including a minimum-change sensitivity analysis;
- accuracy coupling and leave-one-task-out prediction of its sign, for raw ODI at all layers and for both indices at the representative layers;
- the true- versus shuffled-label comparison, restricted to layer trajectories available under both label conditions.

The participant-disjoint Sleep-EDF analysis of the article retrains the networks without the shared participant (see below); the evaluation-set repetition computed by `analyses.py` is kept for reference.

Bootstrap intervals resample trained networks within each task (5,000 draws, seed 2026). For cross-task prediction, sign accuracy is averaged over trajectories within each held-out task and then over tasks with equal weight, and every bootstrap draw refits both prediction rules.

## Additional representative-layer analyses

These analyses use the same representative layers, held-out windows and estimator as above, for networks with six seeds in every configuration.

| Script | Purpose |
|---|---|
| `anchored/revision_gpu.py` | Measurements on saved checkpoints: canonical, equal-power and 2-Hz partitions; low-amplitude anchors; response norms; channel-shuffle, time-shift and cross-window permutation nulls; per-branch and branch-normalized TSception layers; ShallowConvNet logarithm floor; linear probes (`probe`); held-out-subject networks (`rotation`) |
| `anchored/revision_atcnet_windows.py` | ATCNet window classifiers and the window-normalized average of the logits |
| `pipelines/train_sleepedf_disjoint.py` | Retraining of the Sleep-EDF networks without the training recording whose participant also contributes a held-out recording |
| `anchored/revision_init_check.py` | Parameters shared across tasks by networks with the same seed at initialization |
| `anchored/revision_gpu_analysis.py` | Statistics of these measurements (writes `results/revision/gpu.json`) |
| `anchored/revision_offline.py`, `revision_offline_revised.py` | Coupling with and without initialization, matched-epoch association, operation-group, architecture-only and majority rules with balanced accuracy and Cohen's kappa, relative thresholds, label-control effect sizes (writes `results/revision_revised/offline.json`) |
| `anchored/revision_restats.py` | The statistics of `anchored/analyses.py` on these measurements (`results/anchored_revised*/statistics.json`) |
| `anchored/revision_atcnet_windows_analysis.py`, `export_band_limits.py`, `export_measurements.py` | ATCNet window summary, exact band limits and Fourier-bin indices, merged measurement tables |

```bash
# Measurements (require the prepared datasets and trained model parameters, which are not distributed)
python anchored/revision_gpu.py measure --task bci2a --label-mode true --project path/to/project --out path/to/measurements
python anchored/revision_gpu.py probe --task bci2a --project path/to/project --out path/to/measurements
python anchored/revision_atcnet_windows.py --task bci2a --project path/to/project --out path/to/measurements/atcnet_windows
python pipelines/train_sleepedf_disjoint.py <arguments of pipelines/train_sleepedf_arch_dynamics.py>

# Statistics from the included measurement tables
python anchored/revision_gpu_analysis.py
python anchored/revision_offline_revised.py
python anchored/revision_atcnet_windows_analysis.py
```

`results/revision/measurements/` holds the layer-level measurements of these analyses, one compressed table per measurement run (the per-checkpoint rows written by `revision_gpu.py`, merged by `export_measurements.py`), together with the ATCNet window-classifier tables and the selected held-out windows. `revision_gpu_analysis.py` reads per-checkpoint files from the folder named by `HSRG_MEASUREMENTS` when they are present and these tables otherwise. Parts that compare with training records or measurement logs (accuracy recomputation, the 60-epoch EEG-Conformer runs, the participant-disjoint retraining, the rotation audit and the initialization check) need those records, which accompany the trained models; without them these parts are skipped and their entries in `gpu.json` are kept. `results/revision/band_limits_exact.csv` lists the full-precision limits and first and last Fourier-bin index of every band in the three partitions, and `results/revision/learning_curves_history.csv` the per-epoch training and held-out accuracy and loss of every network.

## Compact summaries of the all-layer measurements

```bash
python scripts/summarize_p300_paired.py --input results/p300/fixed_hook_layer_seed.csv --out outputs/p300_fixed_hook_summary.csv
python scripts/reproduce_taxonomy_bootstrap.py --input results/taxonomy/four_task_predictions.csv --out outputs/four_task_bootstrap.csv
python scripts/reproduce_taxonomy_bootstrap.py --input results/taxonomy/three_task_excluding_sleep_predictions.csv --out outputs/three_task_bootstrap.csv
python scripts/taxonomy_exclude_dataset_sensitivity.py --joined results/taxonomy/joined_layer_checkpoint_metrics.csv \
    --taxonomy results/taxonomy/architecture_taxonomy_layer_rows.csv --datasets bci2a,seediv,p300 \
    --out outputs/refit_predictions.csv --summary outputs/refit_summary.csv --fold-table outputs/refit_folds.csv --draws 5000 --seed 20260927
python scripts/reaggregate_analytic_gaussian_null.py --input results/gaussian/analytic_gaussian_rows.csv --summary outputs/analytic_gaussian_summary.csv
python scripts/reproduce_regularizer_ci.py --input results/regularizer/tier3_arm4_vs_arm2_pairs.csv --out outputs/regularizer_ci.csv
python scripts/summarize_seediv_expanded_audit.py --input results/seediv/fixed_hook_seed_layer_checkpoint_summary.csv --out outputs/seediv_summary.csv
# SEED-IV representative-layer measurements (one non-overlapping 4-s window per held-out trial):
python pipelines/run_seediv_expanded_audit.py --cache path/to/seediv_4s_onewindow.npz --checkpoints path/to/seediv_models --out outputs/seediv_expanded
```

The regularizer analysis uses a feature-centred smooth surrogate (epsilon `1e-8`, regularizer batch of 4, applied every fourth step, weight 0.05) and compares architecture-conditioned targets with ODI minimization; paired intervals are in `results/regularizer/authoritative_ci.csv`.

## Data

The EEG datasets are publicly available from their original distributors under their original access terms: BCI Competition IV-2a, Sleep-EDF (PhysioNet), SEED-IV and BNCI2014-009. Raw EEG and trained model parameters are not redistributed. Rerunning the measurement pipelines requires the datasets and compatible trained models.

## License

The project code is unlicensed. Runtime dependencies retain their own licenses; see `THIRD_PARTY_NOTICES.md`.
