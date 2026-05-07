# Volatility in Suppression — Data & Code Release

**Environmental volatility shifts visual search from capture to caution**

This release accompanies the manuscript and contains the de-identified data, the analysis code, the precomputed result tables, and the publication figures needed to reproduce every statistic and every figure reported in the paper.

## Overview

Real-world distractors occur in environments whose states change at different rates. We asked whether such volatility alters early attentional gating or instead changes the criterion for committing to a response. Observers performed an additional-singleton search task with concurrent eye tracking while distractor presence followed high- or low-volatility Markov sequences, with overall distractor prevalence held constant at 50%.

Two routes through which volatility reaches selective attention:

- **Structural route** — the same local same-location repetition-learning rule, fed a different mixture of trial histories, produces a different mean phenotype.
- **Modulatory route** — a per-trial shift in decision criterion that surfaces at the post-selective verification stage and on the latent decision boundary.

In this design, the structural route accounts for volatility's apparent effect on early selection, and the modulatory route carries its post-selective signature.

## Repository layout

```
data_release/
├── README.md
├── pyproject.toml                    # uv-managed Python environment
├── code/                             # 15 analysis scripts
│   ├── plot_config.py                # shared figure styling
│   ├── stats_helpers.py              # shared inference helpers
│   ├── merge_behavior.py             # raw .mat → behavior_all.csv
│   ├── merge_eyetracking.py          # raw .mat → eyetracking_all.csv
│   ├── analyze_behavior.py           # behavioral pipeline
│   ├── analyze_eyetracking.py        # eye-tracking pipeline
│   ├── rep_truncation_check.py       # rep 1–3 truncation audit (method.md)
│   ├── rep_aware_rt_audit.py         # repetition-aware RT audit (§3.5 DDM rep-mixture)
│   ├── first_saccade_latency_audit.py# first-saccade latency partition (§3.7)
│   ├── equivalence_and_correction_audit.py  # TOST + Holm/BH for the absent family (§3.5)
│   ├── make_figure1.py               # paradigm figure
│   ├── make_results_figures.py       # fig 2 / 3 / 4 / 5
│   ├── fit_hssm_ddm_three_level.py   # HSSM M0–M3 hierarchical Bayesian DDM
│   ├── post_fit_hssm_contrasts.py    # cell contrasts from HSSM InferenceData
│   └── fit_vkf_ddm_reduced_va_subjectwise.py  # reduced VKF (Null/v/a/va)
├── data/
│   ├── behavior_all.csv              # merged behavioural trials (4.7 MB)
│   ├── behavior_info.csv             # subject metadata
│   ├── eyetracking_all.csv           # merged eye-tracking trials (17.6 MB)
│   ├── README.md                     # column dictionary
│   └── raw/                          # de-identified raw .mat (16 MB total)
│       ├── behavior/                 # s<sub>_exp<session>.mat (96 files)
│       └── eyetracking/              # s<sub>_eye_exp<session>.mat (46 files)
├── results/
│   ├── stat_index/                   # manuscript_stats_report.md + CSV/JSON tables
│   ├── modeling_hssm_three_level_full/  # HSSM summary CSVs/JSON + LOO + cell contrasts
│   │                                   # NOTE: large *_idata.nc files are NOT shipped;
│   │                                   # regenerate with fit_hssm_ddm_three_level.py
│   └── modeling_vkf_reduced_va_subjectwise/  # VKF subjectwise fits
└── figures/
    ├── figure1.{png,pdf}             # paradigm + Markov sequences
    ├── fig2_paradox.{png,pdf}        # trial-pooled signatures
    ├── fig3_absent_profile.{png,pdf} # 5-measure absent-trial profile
    ├── fig4_learning.{png,pdf}       # V × R curves
    └── fig5_modeling.{png,pdf}       # HSSM + reduced-VKF model comparison
```

Total release size: **~44 MB** (code 2 MB · figures 2 MB · derived data 22 MB · raw data 16 MB · result tables 3 MB).

## Reproducibility

The Python environment is managed with [uv](https://github.com/astral-sh/uv).

```bash
# Set up the environment (Python ≥ 3.10).
uv sync

# Or, if you also want to refit the HSSM Bayesian DDM:
uv sync --extra modeling
```

All analysis commands are run from the `data_release/` root.

### Reproduce the manuscript statistics

The full manuscript-statistics index (`results/stat_index/manuscript_stats_report.md` + accompanying CSV/JSON) is shipped as a frozen snapshot. The numbers can be regenerated end-to-end via the behavioural and eye-tracking pipelines plus four targeted audit scripts (each writes a markdown report to `results/report/`):

```bash
uv run python code/analyze_behavior.py                 # core behavioural ANOVAs/descriptives
uv run python code/analyze_eyetracking.py              # core eye-tracking ANOVAs/descriptives
uv run python code/rep_truncation_check.py             # rep 1–3 truncation slope tests
uv run python code/equivalence_and_correction_audit.py # TOST + Holm/BH on the 5-measure absent family
uv run python code/first_saccade_latency_audit.py      # first-saccade latency partition (§3.7)
uv run python code/rep_aware_rt_audit.py               # repetition-aware RT audit (§3.5 DDM rep-mixture)
```

### Reproduce all manuscript figures

```bash
uv run python code/make_figure1.py            # paradigm + Markov sequences
uv run python code/make_results_figures.py   # fig 2 / 3 / 4 / 5
```

`make_results_figures.py` regenerates Figures 2, 3, and 4 directly from `data/behavior_all.csv` and `data/eyetracking_all.csv`. It will also regenerate Figure 5 if HSSM `*_idata.nc` files are present in `results/modeling_hssm_three_level_full/`; otherwise it skips Fig 5 with an instruction to fit the model first (see below). The pre-rendered `fig5_modeling.{png,pdf}` are shipped under `figures/` regardless.

### Re-fit the Bayesian DDM (Figure 5)

The hierarchical HSSM fits produce ArviZ `*_idata.nc` files which are too large to ship in the repository (~2 GB). To regenerate them from scratch:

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

## Subject exclusions

Three subjects are excluded from all reported analyses by pre-defined criteria (eye-tracking quality + accuracy floor): `sub ∈ {7, 14, 17}`. The retained sample is **n = 21** out of 24 enrolled. The exclusion set is applied at the start of every analysis script via `EXCLUDED_SUBS` / `--exclude`.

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
