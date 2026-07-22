# Revision review numerical QC (2026-07-21)

Current data sources: `behavior_all.csv` and recovered `eyetracking_all_recovered.csv`; subjects 7, 14, and 17 excluded; preprocessing mirrors `make_results_figures.py`.

## Five distractor-absent measures

| Measure | n | high − low | dz | t | p |
|---|---:|---:|---:|---:|---:|
| RT (ms) | 21 | +113.3322 | +0.454 | +2.080 | 0.0506 |
| Error rate (pp) | 21 | -0.9129 | -0.537 | -2.459 | 0.0232 |
| Target latency (ms) | 21 | +6.8682 | +0.090 | +0.413 | 0.6841 |
| Total fixations | 21 | +0.3384 | +0.557 | +2.552 | 0.0190 |
| Final-target dwell (ms) | 21 | +80.4935 | +0.447 | +2.046 | 0.0541 |

## Joint tests and directional composite

- Hotelling T² = 13.946, F(5, 16) = 2.231, p = 0.1015.
- Sign-oriented, SD-scaled but **not mean-centered** five-measure sum: t(20) = 3.005, p = 0.0070.
- Analogous three-eye-measure sum: t(20) = 2.313, p = 0.0315.
- Conventional mean-centered z-score sum: mean = +0.000000, t = +0.000, p = 1.0000.
- Interpretation: the manuscript's reported t = 3.01 and eye-only t = 2.31 are reproducible only if 'standardised' means division by each contrast SD without mean-centering. The Methods should state that formula explicitly and should not call the contrast pre-specified unless there is a dated pre-analysis record.

## All-run-position pooled oculomotor capture

- n = 21; high − low = +7.88 pp; t(20) = +3.941; p = 0.0008; dz = +0.860.

## Recovered-data absent-run-position interactions

This recomputes the declared primary five-measure family on the recovered eye table (RT, error rate, target latency, total fixations, final-target dwell).

| Measure | Volatility × run-position F | p |
|---|---:|---:|
| RT | 1.514 | 0.2323 |
| Error rate | 0.174 | 0.8411 |
| Target latency | 1.297 | 0.2845 |
| Total fixations | 1.682 | 0.1988 |
| Final-target dwell | 0.672 | 0.5162 |

Minimum interaction p = 0.1988.
