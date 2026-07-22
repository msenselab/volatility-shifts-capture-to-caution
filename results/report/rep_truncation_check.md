# Rep 1-3 vs rep 1-4 truncation check

Re-runs the §3.2 / §3.6 / §3.7 RM-ANOVAs and the §3.7 LMM slope-equivalence
LRTs on rep 1-3 (the level the method explicitly screened to a 31-subsequence
floor) and compares to the published rep 1-4 numbers.

## First-saccade-to-distractor

### rep 1-4 (current)  (n_subj=21, n_cells=168)

**RM-ANOVA**
```
  Volatility            : F(1, 20) = 1.09, p = 0.308, η²p≈0.052
  Repetition            : F(3, 60) = 51.50, p = 0.000, η²p≈0.720
  Volatility × Repetition: F(3, 60) = 5.04, p = 0.004, η²p≈0.201
```

**LMM slope-vs-offset (LRT)**
```
  χ²(1) = 2.37, p = 0.124, ΔAIC(slope−offset) = -0.37
  slope_low  = -0.0652
  slope_high = -0.0454
  interaction (Δslope) = +0.0199 (SE = 0.0129, 95% CI [-0.0053, +0.0451])
  slope-equivalent verdict: PRESERVED (LRT p > .05)
```

**Cell means**

| volatility | rep | mean |
|---|---|---|
| high | 1 | 0.454 |
| high | 2 | 0.319 |
| high | 3 | 0.246 |
| high | 4 | 0.328 |
| low | 1 | 0.457 |
| low | 2 | 0.298 |
| low | 3 | 0.264 |
| low | 4 | 0.251 |

### rep 1-3 (method-faithful)  (n_subj=21, n_cells=126)

**RM-ANOVA**
```
  Volatility            : F(1, 20) = 0.00, p = 0.985, η²p≈0.000
  Repetition            : F(2, 40) = 82.82, p = 0.000, η²p≈0.805
  Volatility × Repetition: F(2, 40) = 1.42, p = 0.253, η²p≈0.066
```

**LMM slope-vs-offset (LRT)**
```
  χ²(1) = 0.20, p = 0.656, ΔAIC(slope−offset) = +1.80
  slope_low  = -0.0966
  slope_high = -0.1044
  interaction (Δslope) = -0.0077 (SE = 0.0173, 95% CI [-0.0417, +0.0263])
  slope-equivalent verdict: PRESERVED (LRT p > .05)
```

**Cell means**

| volatility | rep | mean |
|---|---|---|
| high | 1 | 0.454 |
| high | 2 | 0.319 |
| high | 3 | 0.246 |
| low | 1 | 0.457 |
| low | 2 | 0.298 |
| low | 3 | 0.264 |


## Target latency (ms)

### rep 1-4 (current)  (n_subj=21, n_cells=168)

**RM-ANOVA**
```
  Volatility            : F(1, 20) = 0.21, p = 0.653, η²p≈0.010
  Repetition            : F(3, 60) = 10.64, p = 0.000, η²p≈0.347
  Volatility × Repetition: F(3, 60) = 4.48, p = 0.007, η²p≈0.183
```

**LMM slope-vs-offset (LRT)**
```
  χ²(1) = 4.35, p = 0.037, ΔAIC(slope−offset) = -2.35
  slope_low  = -25.4117
  slope_high = +1.8540
  interaction (Δslope) = +27.2656 (SE = 12.9810, 95% CI [+1.8228, +52.7085])
  slope-equivalent verdict: NOT PRESERVED (LRT p <= .05)
```

**Cell means**

| volatility | rep | mean |
|---|---|---|
| high | 1 | 589.8 |
| high | 2 | 535.4 |
| high | 3 | 538.8 |
| high | 4 | 594.8 |
| low | 1 | 609.6 |
| low | 2 | 542.8 |
| low | 3 | 517.5 |
| low | 4 | 533.3 |

### rep 1-3 (method-faithful)  (n_subj=21, n_cells=126)

**RM-ANOVA**
```
  Volatility            : F(1, 20) = 0.01, p = 0.946, η²p≈0.000
  Repetition            : F(2, 40) = 24.23, p = 0.000, η²p≈0.548
  Volatility × Repetition: F(2, 40) = 2.25, p = 0.119, η²p≈0.101
```

**LMM slope-vs-offset (LRT)**
```
  χ²(1) = 1.29, p = 0.256, ΔAIC(slope−offset) = +0.71
  slope_low  = -46.0242
  slope_high = -25.4769
  interaction (Δslope) = +20.5473 (SE = 18.0296, 95% CI [-14.7907, +55.8853])
  slope-equivalent verdict: PRESERVED (LRT p > .05)
```

**Cell means**

| volatility | rep | mean |
|---|---|---|
| high | 1 | 589.8 |
| high | 2 | 535.4 |
| high | 3 | 538.8 |
| low | 1 | 609.6 |
| low | 2 | 542.8 |
| low | 3 | 517.5 |


## RT cost (ms)

### rep 1-4 (current)  (n_subj=21, n_cells=168)

**RM-ANOVA**
```
  Volatility            : F(1, 20) = 4.83, p = 0.040, η²p≈0.195
  Repetition            : F(3, 60) = 33.12, p = 0.000, η²p≈0.624
  Volatility × Repetition: F(3, 60) = 2.39, p = 0.078, η²p≈0.107
```

**LMM slope-vs-offset (LRT)**
```
  χ²(1) = 3.91, p = 0.048, ΔAIC(slope−offset) = -1.91
  slope_low  = -34.1028
  slope_high = -18.1077
  interaction (Δslope) = +15.9951 (SE = 8.0386, 95% CI [+0.2395, +31.7507])
  slope-equivalent verdict: NOT PRESERVED (LRT p <= .05)
```

**Cell means**

| volatility | rep | mean |
|---|---|---|
| high | 1 | 171.6 |
| high | 2 | 97.7 |
| high | 3 | 83.4 |
| high | 4 | 116.0 |
| low | 1 | 220.7 |
| low | 2 | 130.1 |
| low | 3 | 106.2 |
| low | 4 | 115.0 |

### rep 1-3 (method-faithful)  (n_subj=21, n_cells=126)

**RM-ANOVA**
```
  Volatility            : F(1, 20) = 10.22, p = 0.005, η²p≈0.338
  Repetition            : F(2, 40) = 98.44, p = 0.000, η²p≈0.831
  Volatility × Repetition: F(2, 40) = 2.13, p = 0.133, η²p≈0.096
```

**LMM slope-vs-offset (LRT)**
```
  χ²(1) = 1.84, p = 0.174, ΔAIC(slope−offset) = +0.16
  slope_low  = -57.0446
  slope_high = -44.5827
  interaction (Δslope) = +12.4619 (SE = 9.1362, 95% CI [-5.4450, +30.3688])
  slope-equivalent verdict: PRESERVED (LRT p > .05)
```

**Cell means**

| volatility | rep | mean |
|---|---|---|
| high | 1 | 171.7 |
| high | 2 | 97.8 |
| high | 3 | 82.5 |
| low | 1 | 220.4 |
| low | 2 | 130.2 |
| low | 3 | 106.3 |

