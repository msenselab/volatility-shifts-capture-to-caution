# Volatility in Suppression — Data & Code Release

**Environmental volatility shifts visual search from capture to caution**

This release accompanies the manuscript and contains the de-identified data, the analysis code, the precomputed result tables, and the publication figures needed to reproduce every statistic and every figure reported in the paper.

## Overview

Real-world distractors occur in environments whose states change at different rates. We asked whether such volatility alters early attentional gating or instead changes the criterion for committing to a response. Observers performed an additional-singleton search task with concurrent eye tracking while distractor presence followed high- or low-volatility Markov sequences, with overall distractor prevalence held constant at 50%.

Two routes through which volatility reaches selective attention:

- **Structural route** — the same local same-location repetition-learning rule, fed a different mixture of trial histories, produces a different mean phenotype.
- **Modulatory route** — a per-trial shift in decision criterion that surfaces at the post-selective verification stage and on the latent decision boundary.

In this design, the structural route accounts for volatility's apparent effect on early selection, and the modulatory route carries its post-selective signature.

## Eye-tracking data: original vs. recovered

Two merged eye-tracking tables are shipped, with **identical columns and row count**:

- **`data/eyetracking_all_recovered.csv` — the canonical analysis input.** Every analysis
  script and figure in this release reads this file.
- **`data/eyetracking_all.csv` — the original export, kept for transparency.**

The original EyeLink→MATLAB export discarded a trial's gaze summary whenever no *new*
fixation began inside the fixation-cross window (`fNfix > 0 && sNfix > 0`), so trials on
which the observer simply held fixation from the inter-trial interval were dropped and
appeared as `snfix == 0`. `code/recover_eyetracking_from_edf.py` reconstructs the gaze
measures for those trials directly from the raw EDF files (validated by reproducing the
exported values at ~100% on every export-written trial), recovering 4,380 trials across
the retained sample. See `data/README.md` and the audit reports under `results/report/`
for full detail.

## Repository layout

```
data_release/
├── README.md
├── pyproject.toml                    # uv-managed Python environment
├── code/                             # 24 analysis scripts
│   ├── plot_config.py                # shared figure styling
│   ├── stats_helpers.py              # shared inference helpers
│   ├── merge_behavior.py             # raw .mat → behavior_all.csv
│   ├── merge_eyetracking.py          # raw .mat → eyetracking_all.csv
│   ├── recover_eyetracking_from_edf.py  # raw .edf → eyetracking_all_recovered.csv (needs EDFs; see below)
│   ├── analyze_behavior.py           # behavioural pipeline → results/behavior/
│   ├── analyze_eyetracking.py        # eye-tracking pipeline (recovered) → results/eyetracking/
│   ├── make_figure1.py               # paradigm figure
│   ├── make_results_figures.py       # fig 2 / 3 / 4 / S2 / 5
│   ├── first_saccade_latency_by_repetition.py  # §S6 present first-saccade latency → figS3
│   ├── revision_review_qc.py         # canonical QC: 5-measure absent family, composite, Hotelling, pooled capture
│   ├── equivalence_and_correction_audit.py  # TOST + Holm/BH for the absent family
│   ├── first_saccade_latency_audit.py       # first-saccade latency partition
│   ├── rep_truncation_check.py       # rep 1–3 truncation audit
│   ├── rep_aware_rt_audit.py         # repetition-aware RT audit (DDM rep-mixture)
│   ├── absent_state_inertia_audit.py        # reviewer audit: caution vs. task-set inertia
│   ├── reviewer_primary_family_audit.py     # reviewer audit: primary absent-trial family
│   ├── exclusion_audit.py            # subject-exclusion rationale
│   ├── tar_latency_zero_sentinel_audit.py   # documents the zero-sentinel that motivated recovery
│   ├── recovered_contrasts_audit.py         # published vs. masked vs. recovered contrasts
│   ├── recovered_first_saccade_audit.py     # published vs. masked vs. recovered first-saccade latency
│   ├── fit_hssm_ddm_three_level.py   # HSSM M0–M3 hierarchical Bayesian DDM
│   ├── post_fit_hssm_contrasts.py    # cell contrasts from HSSM InferenceData
│   └── fit_vkf_ddm_reduced_va_subjectwise.py  # reduced VKF (Null/v/a/va)
├── data/
│   ├── behavior_all.csv              # merged behavioural trials (4.6 MB)
│   ├── behavior_info.csv             # subject metadata
│   ├── eyetracking_all_recovered.csv # merged eye-tracking trials, EDF-recovered — CANONICAL (19 MB)
│   ├── eyetracking_all.csv           # merged eye-tracking trials, original export (17 MB)
│   ├── README.md                     # column dictionary
│   └── raw/                          # de-identified raw exports
│       ├── behavior/                 # s<sub>_exp<session>.{mat,txt} (48 + 48 files)
│       └── eyetracking/              # s<sub>_eye_exp<session>.mat (46 files; 2 sessions absent for s14/s17)
├── results/
│   ├── behavior/                     # behavioural ANOVA tables + summary
│   ├── eyetracking/                  # eye-tracking ANOVA tables + QC (from recovered data)
│   ├── report/                       # audit / QC markdown reports (see below)
│   ├── modeling_hssm_three_level_full/  # HSSM summary CSVs/JSON + LOO + cell contrasts
│   │                                    # NOTE: large *_idata.nc files are NOT shipped;
│   │                                    # regenerate with fit_hssm_ddm_three_level.py
│   └── modeling_vkf_reduced_va_subjectwise/  # VKF subjectwise fits
└── figures/
    ├── figure1.{png,pdf,svg}         # paradigm + Markov sequences
    ├── fig2_paradox.{png,pdf}        # trial-pooled signatures
    ├── fig3_learning.{png,pdf}       # V × R repetition-learning curves
    ├── fig4_absent_profile.{png,pdf} # 5-measure distractor-absent profile
    ├── fig5_modeling.{png,pdf}       # HSSM + reduced-VKF model comparison
    ├── figS2_absent_paired.{png,pdf} # per-participant absent-trial paired panels
    └── figS3_present_first_saccade_latency.{png,pdf}  # present-trial first-saccade latency × repetition
```

Total release size: **~62 MB** (derived data 41 MB · raw data 17 MB · figures 3 MB · code 1 MB · result tables 1 MB).

## Reproducibility

The Python environment is managed with [uv](https://github.com/astral-sh/uv). Python 3.11 is required (the modeling extra pins `hssm`, which needs 3.11–3.13). `pingouin` is pinned to `<0.6` to match the column names used throughout the analysis code.

```bash
# Set up the environment.
uv sync

# Or, if you also want to refit the HSSM Bayesian DDM:
uv sync --extra modeling
```

All analysis commands are run from the `data_release/` root.

### Reproduce the manuscript statistics

```bash
uv run python code/analyze_behavior.py                 # behavioural ANOVAs/descriptives → results/behavior/
uv run python code/analyze_eyetracking.py              # eye-tracking ANOVAs/descriptives (recovered) → results/eyetracking/
uv run python code/revision_review_qc.py               # 5-measure absent family, directional composite, Hotelling T², pooled capture
uv run python code/equivalence_and_correction_audit.py # TOST + Holm/BH on the absent family
uv run python code/rep_truncation_check.py             # rep 1–3 truncation slope tests
uv run python code/first_saccade_latency_audit.py      # first-saccade latency partition
uv run python code/rep_aware_rt_audit.py               # repetition-aware RT audit (DDM rep-mixture)
```

Additional reviewer-response and recovery audits (each writes to `results/report/`, or prints a comparison table):

```bash
uv run python code/absent_state_inertia_audit.py       # caution vs. task-set inertia
uv run python code/reviewer_primary_family_audit.py    # primary absent-trial family
uv run python code/exclusion_audit.py                  # subject-exclusion rationale
uv run python code/tar_latency_zero_sentinel_audit.py  # the zero-sentinel that motivated EDF recovery
uv run python code/recovered_contrasts_audit.py        # published vs. masked vs. recovered (prints)
uv run python code/recovered_first_saccade_audit.py    # published vs. masked vs. recovered first-saccade latency (prints)
```

The `revision_review_qc.py` report reproduces the paper's headline distractor-absent numbers exactly: RT +113.3 ms, error −0.91 pp, target latency +6.9 ms, total fixations +0.34, final-target dwell +80.5 ms; directional composite *t*(20) = 3.01, *p* = .007 (eye-only *t* = 2.31); Hotelling *T*² = 13.95, *F*(5, 16) = 2.23, *p* = .101; trial-pooled oculomotor capture +7.9 pp, *t*(20) = 3.94.

### Reproduce all manuscript figures

```bash
uv run python code/make_figure1.py                        # paradigm + Markov sequences
uv run python code/make_results_figures.py                # fig 2 / 3 / 4 / S2 (fig 5 if HSSM .nc present)
uv run python code/first_saccade_latency_by_repetition.py # figS3
```

`make_results_figures.py` regenerates Figures 2, 3, 4, and S2 directly from `data/behavior_all.csv` and `data/eyetracking_all_recovered.csv`. It also regenerates Figure 5 if HSSM `*_idata.nc` files are present in `results/modeling_hssm_three_level_full/`; otherwise it prints a note and skips Fig 5 (the pre-rendered `fig5_modeling.{png,pdf}` are shipped under `figures/` regardless).

### Re-fit the Bayesian DDM (Figure 5)

The hierarchical HSSM fits produce ArviZ `*_idata.nc` files which are too large to ship (~2 GB). To regenerate them from scratch:

```bash
uv sync --extra modeling   # installs HSSM, PyMC, NumPyro, JAX
uv run python code/fit_hssm_ddm_three_level.py
uv run python code/post_fit_hssm_contrasts.py
uv run python code/make_results_figures.py     # now produces fig 5
```

Each model in the M0–M3 ladder takes 30–90 minutes on a modern CPU/GPU. The summary CSVs (`M{0,1,2,3}_summary.csv`, `loo_comparison.csv`, `cell_contrasts.{json,md}`) generated alongside the `.nc` files are shipped under `results/modeling_hssm_three_level_full/`, so all numbers reported in the manuscript are inspectable without rerunning the fits.

### Rebuild the merged CSVs from raw `.mat`

The merged datasets `data/behavior_all.csv` and `data/eyetracking_all.csv` are committed for convenience. To regenerate them from the raw subject `.mat` files:

```bash
uv run python code/merge_behavior.py
uv run python code/merge_eyetracking.py
```

### Rebuild the recovered eye-tracking CSV

`data/eyetracking_all_recovered.csv` is produced by reconstructing dropped trials from the
raw EyeLink `.edf` files. Those EDFs (~4.5 GB) are too large to ship in this release, so the
already-recovered CSV is provided directly. To rebuild it yourself, obtain the EDFs from the
authors, place them under `data/raw/eyetracking_edf/` (named `VP_s<sub>_exp<session>.edf`),
install the recovery extra, and run:

```bash
uv sync --extra recovery
uv run python code/recover_eyetracking_from_edf.py
```

## Subject exclusions

Three subjects are excluded from all reported analyses by pre-defined criteria (eye-tracking quality + accuracy floor): `sub ∈ {7, 14, 17}`. The retained sample is **n = 21** out of 24 enrolled. The exclusion set is applied at the start of every analysis script via `EXCLUDED_SUBS` / `--exclude`; see `results/report/exclusion_audit.md`.

## Citation

If you use these data or code, please cite the manuscript (see `CITATION.cff` if present, or the journal version once published).

## Authors

- **Nan Qiu** — Conceptualization, data collection, analysis, writing
- **Fredrik Allenmark** — Conceptualization, analysis, methodology
- **Hermann J. Müller** — Supervision, funding, writing
- **Zhuanghua Shi** — Supervision, Conceptualization,funding, conceptualization, analysis, writing

Neuro-cognitive Psychology, LMU Munich.

## Funding

- DFG grants MU 773/16-2, MU 773/14-2
- China Scholarship Council (CSC) award to NQ

## License

Code released under the MIT license — see `LICENSE`.
De-identified data and derived result tables released under CC BY 4.0 — see `LICENSE-DATA`.
