# Within-rep RT audit: does volatility-on-RT survive matching on rep?

**Question.** The HSSM models (M0–M3) include no repetition regressor on `v`. With high-vol's Markov sequence putting ~70% of distractor-present trials at rep-1 vs low-vol's 31%, the M1 drift contrast Δv = −0.29 on present trials may be rep-mixture absorption rather than a per-trial volatility-on-drift effect. This test asks the empirical premise directly: at matched rep, does RT_present still differ across volatility?

**Decision rule.**

- **RT_present invariant at matched rep** (per-rep paired t all p > .05; 2×3 RM-ANOVA volatility main effect p > .05) → drift contrast is necessarily rep-mixture absorption.
- **RT_present differs at matched rep** → genuine per-trial volatility-on-RT signal exists; warrants HSSM refit with `Dist_repe` regressor (Test 3).

## Filter: HSSM-matched (RT 0.150-4.000 s, all trials including errors, no IQR trim)

n subjects = 21

### Trial counts (present trials, summed across subjects)

| volatility | rep 1 | rep 2 | rep 3+ |
|---|---|---|---|
| high | 10578 | 3166 | 1330 |
| low | 4554 | 3387 | 6955 |

### Per-rep paired t on RT_present (high vs low)

| rep | n | RT_high (ms) | RT_low (ms) | Δ (high − low) | t | df | p | dz |
|---|---|---|---|---|---|---|---|---|
| 1 | 21 | 1317.5 | 1222.2 | +95.3 | +1.149 | 20 | 0.2641 | +0.251 |
| 2 | 21 | 1238.1 | 1127.5 | +110.6 | +1.383 | 20 | 0.1820 | +0.302 |
| 3 | 21 | 1240.4 | 1088.8 | +151.6 | +1.844 | 20 | 0.0801 | +0.402 |

### 2 (volatility) × 3 (rep) RM-ANOVA on RT_present

```
  Volatility            : F(1, 20) = 2.15, p = 0.1580, ηp² = 0.097
  Repetition            : F(2, 40) = 50.66, p = 0.0000, ηp² = 0.717
  Volatility × Repetition: F(2, 40) = 8.60, p = 0.0010, ηp² = 0.301
```

### Sanity check: per-rep RT cost (present − absent), expected ~+172/+220, +98/+130, +83/+106 high/low

| rep | cost_high (ms) | cost_low (ms) | Δ (high − low) |
|---|---|---|---|
| 1 | 209.3 | 255.2 | -45.9 |
| 2 | 129.9 | 160.5 | -30.6 |
| 3 | 132.3 | 121.8 | +10.4 |

### Absent-trial baseline (rep-immune)

- absent high: 1108.2 ms
- absent low:  967.0 ms
- absent rise (high − low): +141.2 ms

## Filter: Manuscript-matched (HSSM filter + correct-only + IQR trim)

n subjects = 21

### Trial counts (present trials, summed across subjects)

| volatility | rep 1 | rep 2 | rep 3+ |
|---|---|---|---|
| high | 9333 | 2836 | 870 |
| low | 4159 | 3134 | 2114 |

### Per-rep paired t on RT_present (high vs low)

| rep | n | RT_high (ms) | RT_low (ms) | Δ (high − low) | t | df | p | dz |
|---|---|---|---|---|---|---|---|---|
| 1 | 21 | 1204.2 | 1139.6 | +64.6 | +1.175 | 20 | 0.2539 | +0.256 |
| 2 | 21 | 1130.4 | 1049.4 | +81.0 | +1.574 | 20 | 0.1311 | +0.343 |
| 3 | 21 | 1115.0 | 1025.5 | +89.5 | +1.567 | 20 | 0.1329 | +0.342 |

### 2 (volatility) × 3 (rep) RM-ANOVA on RT_present

```
  Volatility            : F(1, 20) = 2.10, p = 0.1630, ηp² = 0.095
  Repetition            : F(2, 40) = 98.44, p = 0.0000, ηp² = 0.831
  Volatility × Repetition: F(2, 40) = 2.13, p = 0.1330, ηp² = 0.096
```

### Sanity check: per-rep RT cost (present − absent), expected ~+172/+220, +98/+130, +83/+106 high/low

| rep | cost_high (ms) | cost_low (ms) | Δ (high − low) |
|---|---|---|---|
| 1 | 171.7 | 220.4 | -48.7 |
| 2 | 97.8 | 130.2 | -32.3 |
| 3 | 82.5 | 106.3 | -23.8 |

### Absent-trial baseline (rep-immune)

- absent high: 1032.5 ms
- absent low:  919.2 ms
- absent rise (high − low): +113.3 ms

## Verdict synthesis

Read the per-rep paired-t and the 2×3 RM-ANOVA volatility row in each table. If both are null, the M1 drift contrast is rep-mixture artefact and the manuscript's dual-mechanism story collapses to a single Stage-3 caution mechanism. If RT_present differs reliably at matched rep, proceed to Test 3 (HSSM refit with `Dist_repe` as a regressor on v).
