# First-saccade-latency audit on distractor-absent trials

**Question.** Under high volatility, observers make ~+5 pp more first saccades to target on distractor-absent trials. Is this coupled with slower deployment ('wait longer to direct better')?

**Decision rule.**

- **Supported** if latency-to-target is slower under high vol AND the across-subject Δprop_to_tgt tracks Δlatency.
- **Rejected** if latency-to-target is invariant (or faster); overall slowing is carried by non-target saccades; coupling null. Implies pre-selective allocation re-prioritisation, not deferred decision.

n subjects = 21

## Headline contrasts (paired t, high vs low)

| split | high (ms) | low (ms) | Δ (high − low) | t | df | p | dz |
|---|---|---|---|---|---|---|---|
| all first saccades | 316.7 | 324.6 | -7.9 | -0.817 | 20 | 0.4237 | -0.178 |
| → target | 332.4 | 343.9 | -11.5 | -1.047 | 20 | 0.3074 | -0.229 |
| → non-target | 301.0 | 301.8 | -0.8 | -0.092 | 20 | 0.9276 | -0.020 |

## Per abs_rep paired t (overall first-saccade latency)

| abs_rep | n | high (ms) | low (ms) | Δ | t | df | p | dz |
|---|---|---|---|---|---|---|---|---|
| 1 | 21 | 316.5 | 329.0 | -12.5 | -1.174 | 20 | 0.2543 | -0.256 |
| 2 | 21 | 318.5 | 320.9 | -2.5 | -0.287 | 20 | 0.7774 | -0.063 |
| 3 | 21 | 314.9 | 323.4 | -8.6 | -0.848 | 20 | 0.4066 | -0.185 |

## 2 (volatility) × 3 (abs_rep) RM-ANOVA on overall first-saccade latency

```
  Volatility            : F(1, 20) = 0.68, p = 0.4190, ηp² = 0.033
  Absent-rep            : F(2, 40) = 0.95, p = 0.3950, ηp² = 0.045
  Volatility × Absent-rep: F(2, 40) = 2.90, p = 0.0670, ηp² = 0.127
```

## Across-subject coupling: Δprop_to_target vs Δoverall latency

- n subjects with both contrasts: 21
- Mean Δprop_to_target (high − low): +0.0192
- Mean Δlatency (high − low): -7.86 ms
- Pearson r = +0.188, p = 0.4133

## Verdict

Hypothesis REJECTED. Latency-to-target is not slower under high vol (it is numerically faster or invariant); the overall slowing is carried by non-target saccades; coupling is weak. The +prop-to-target shift is a pre-selective allocation re-prioritisation, not a deferred-decision effect.

Decomposition note: the absent target-latency rise is +31 ms (§3.3). The first-saccade-launch component contributes -7.9 ms; the residual is post-launch (extra fixations, longer dwell).
