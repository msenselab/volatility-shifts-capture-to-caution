# Rep 1-3 vs rep 1-4 truncation check

Re-runs the §3.2 / §3.6 / §3.7 RM-ANOVAs and the §3.7 LMM slope-equivalence
LRTs on rep 1-3 (the level the method explicitly screened to a 31-subsequence
floor) and compares to the published rep 1-4 numbers.

## First-saccade-to-distractor

### rep 1-4 (current)  (n_subj=21, n_cells=168)

**RM-ANOVA**
```
  Volatility            : F(1, 20) = 1.88, p = 0.185, η²p≈0.086
  Repetition            : F(3, 60) = 41.52, p = 0.000, η²p≈0.675
  Volatility × Repetition: F(3, 60) = 3.21, p = 0.029, η²p≈0.138
```

**LMM slope-vs-offset (LRT)**
```
  χ²(1) = 1.22, p = 0.269, ΔAIC(slope−offset) = +0.78
  slope_low  = -0.0595
  slope_high = -0.0456
  interaction (Δslope) = +0.0139 (SE = 0.0126, 95% CI [-0.0107, +0.0385])
  slope-equivalent verdict: PRESERVED (LRT p > .05)
```

**Cell means**

| volatility | rep | mean |
|---|---|---|
| high | 1 | 0.431 |
| high | 2 | 0.304 |
| high | 3 | 0.232 |
| high | 4 | 0.303 |
| low | 1 | 0.420 |
| low | 2 | 0.277 |
| low | 3 | 0.243 |
| low | 4 | 0.233 |

### rep 1-3 (method-faithful)  (n_subj=21, n_cells=126)

**RM-ANOVA**
```
  Volatility            : F(1, 20) = 0.24, p = 0.626, η²p≈0.012
  Repetition            : F(2, 40) = 67.49, p = 0.000, η²p≈0.771
  Volatility × Repetition: F(2, 40) = 1.36, p = 0.267, η²p≈0.064
```

**LMM slope-vs-offset (LRT)**
```
  χ²(1) = 0.44, p = 0.508, ΔAIC(slope−offset) = +1.56
  slope_low  = -0.0886
  slope_high = -0.0995
  interaction (Δslope) = -0.0109 (SE = 0.0164, 95% CI [-0.0431, +0.0213])
  slope-equivalent verdict: PRESERVED (LRT p > .05)
```

**Cell means**

| volatility | rep | mean |
|---|---|---|
| high | 1 | 0.431 |
| high | 2 | 0.304 |
| high | 3 | 0.232 |
| low | 1 | 0.420 |
| low | 2 | 0.277 |
| low | 3 | 0.243 |


## Target latency (ms)

### rep 1-4 (current)  (n_subj=21, n_cells=168)

**RM-ANOVA**
```
  Volatility            : F(1, 20) = 4.82, p = 0.040, η²p≈0.194
  Repetition            : F(3, 60) = 6.58, p = 0.001, η²p≈0.247
  Volatility × Repetition: F(3, 60) = 4.24, p = 0.009, η²p≈0.175
```

**LMM slope-vs-offset (LRT)**
```
  χ²(1) = 5.44, p = 0.020, ΔAIC(slope−offset) = -3.44
  slope_low  = -19.8278
  slope_high = +4.4248
  interaction (Δslope) = +24.2526 (SE = 10.3022, 95% CI [+4.0603, +44.4449])
  slope-equivalent verdict: NOT PRESERVED (LRT p <= .05)
```

**Cell means**

| volatility | rep | mean |
|---|---|---|
| high | 1 | 528.0 |
| high | 2 | 487.3 |
| high | 3 | 483.1 |
| high | 4 | 544.1 |
| low | 1 | 514.5 |
| low | 2 | 460.7 |
| low | 3 | 442.9 |
| low | 4 | 454.3 |

### rep 1-3 (method-faithful)  (n_subj=21, n_cells=126)

**RM-ANOVA**
```
  Volatility            : F(1, 20) = 2.18, p = 0.155, η²p≈0.098
  Repetition            : F(2, 40) = 13.98, p = 0.000, η²p≈0.412
  Volatility × Repetition: F(2, 40) = 1.12, p = 0.337, η²p≈0.053
```

**LMM slope-vs-offset (LRT)**
```
  χ²(1) = 0.99, p = 0.320, ΔAIC(slope−offset) = +1.01
  slope_low  = -35.8234
  slope_high = -22.4139
  interaction (Δslope) = +13.4095 (SE = 13.4483, 95% CI [-12.9493, +39.7682])
  slope-equivalent verdict: PRESERVED (LRT p > .05)
```

**Cell means**

| volatility | rep | mean |
|---|---|---|
| high | 1 | 528.0 |
| high | 2 | 487.3 |
| high | 3 | 483.1 |
| low | 1 | 514.5 |
| low | 2 | 460.7 |
| low | 3 | 442.9 |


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

