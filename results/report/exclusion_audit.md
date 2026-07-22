# Subject-exclusion audit (2026-07-09)

## 1. Do the Methods criteria reproduce the exclusion set?

**Accuracy < 70%.** Excludes `[]` (minimum observed accuracy = 0.939, subject 24).

**> 30% missing target-latency samples in either session.** Excludes `[2, 5, 7, 8, 9, 19, 23]` — seven subjects, and *not* 14 or 17.

**Missing an eye-tracking session in `data/raw/eyetracking/`.** Excludes `[14, 17]`.

Neither stated criterion yields the manuscript set `[7, 14, 17]`. Session incompleteness accounts for [14, 17]; **subject 7 has both raw sessions, 94.6% accuracy, and is not the worst subject on any quality index computed here.**

### Per-subject quality table

| sub | accuracy | worst-session missing % | raw exp1 | raw exp2 | manuscript-excluded |
|---|---|---|---|---|---|
| 1 | 0.980 | 22.6 | ok | ok |  |
| 2 | 0.978 | 34.1 | ok | ok |  |
| 3 | 0.968 | 14.4 | ok | ok |  |
| 4 | 0.982 | 8.4 | ok | ok |  |
| 5 | 0.974 | 50.5 | ok | ok |  |
| 6 | 0.972 | 17.6 | ok | ok |  |
| 7 | 0.946 | 34.0 | ok | ok | **yes** |
| 8 | 0.963 | 34.6 | ok | ok |  |
| 9 | 0.989 | 35.8 | ok | ok |  |
| 10 | 0.967 | 16.7 | ok | ok |  |
| 11 | 0.983 | 22.6 | ok | ok |  |
| 12 | 0.986 | 20.3 | ok | ok |  |
| 13 | 0.984 | 2.8 | ok | ok |  |
| 14 | 0.978 | 13.5 | ok | MISSING | **yes** |
| 15 | 0.984 | 24.1 | ok | ok |  |
| 16 | 0.981 | 18.7 | ok | ok |  |
| 17 | 0.964 | 1.2 | ok | MISSING | **yes** |
| 18 | 0.989 | 11.8 | ok | ok |  |
| 19 | 0.940 | 33.0 | ok | ok |  |
| 20 | 0.988 | 20.1 | ok | ok |  |
| 21 | 0.993 | 6.7 | ok | ok |  |
| 22 | 0.955 | 24.5 | ok | ok |  |
| 23 | 0.982 | 31.5 | ok | ok |  |
| 24 | 0.939 | 16.7 | ok | ok |  |

## 2. Headline contrasts with subject 7 restored

### manuscript sample (n = 21; excl. 7, 14, 17) — N = 21

**Matched-repetition oculomotor capture, 2 (Volatility) x 3 (Repetition) RM-ANOVA**

- Volatility main effect: F(1, 20) = 0.24, p = 0.626  (n = 21)

**Distractor-absent five-measure family (paired t, high - low)**

| measure | high | low | Δ | t | p | dz |
|---|---|---|---|---|---|---|
| RT (ms) | 1040.7 | 902.2 | +138.5 | +1.671 | 0.1102 | +0.365 |
| Error rate (%) | 1.8 | 2.7 | -0.9 | -2.459 | 0.0232 | -0.537 |
| Target latency (ms) | 376.5 | 345.4 | +31.1 | +2.640 | 0.0157 | +0.576 |
| Total fixations | 2.6 | 2.3 | +0.3 | +2.751 | 0.0123 | +0.600 |
| Final-target dwell (ms) | 531.2 | 435.2 | +96.0 | +2.464 | 0.0229 | +0.538 |

### completeness-only sample (n = 22; excl. 14, 17) — N = 22

**Matched-repetition oculomotor capture, 2 (Volatility) x 3 (Repetition) RM-ANOVA**

- Volatility main effect: F(1, 21) = 0.07, p = 0.794  (n = 22)

**Distractor-absent five-measure family (paired t, high - low)**

| measure | high | low | Δ | t | p | dz |
|---|---|---|---|---|---|---|
| RT (ms) | 1052.1 | 900.2 | +151.9 | +1.896 | 0.0718 | +0.404 |
| Error rate (%) | 1.9 | 2.9 | -1.0 | -2.764 | 0.0116 | -0.589 |
| Target latency (ms) | 363.7 | 340.7 | +22.9 | +1.648 | 0.1142 | +0.351 |
| Total fixations | 2.5 | 2.2 | +0.3 | +2.430 | 0.0242 | +0.518 |
| Final-target dwell (ms) | 513.6 | 428.0 | +85.6 | +2.220 | 0.0376 | +0.473 |

> **Pipeline note.** Error rate, target latency, total fixations and final-target dwell reproduce the Figure 3F values for n = 21 exactly (-0.9 pp, +31 ms, +0.3 fixations, +96 ms). RT is computed here from the eye-tracking table rather than the behavioural table and comes out ~+139 ms against the manuscript's +113 ms; RT is not individually reliable in either sample, so this does not affect the comparison below.

## 3. Reading

1. **The Methods exclusion sentence is wrong as written.** No subject falls below the stated 70% accuracy floor, and a >30%-missing-samples rule would drop seven subjects while sparing 14 and 17. The verifiable reason for dropping 14 and 17 is that their second eye-tracking session does not exist. No criterion in the repository selects subject 7.

2. **Subject 7's exclusion is load-bearing for one primary-family measure.** The matched-repetition capture null is unaffected (it becomes, if anything, more null). Total fixations and final-target dwell survive. But distractor-absent target latency falls from p = .016 (n = 21) to p = .114 (n = 22), i.e. it is no longer individually reliable once subject 7 is restored.

3. **Therefore the real reason for excluding subject 7 must be recovered and stated, or subject 7 must be reinstated and the target-latency claim softened.** Reviewer 2 already challenges the N = 21 sample; an exclusion rule that cannot be reproduced from the archived data, and that changes a reported p-value, is the worst possible thing to leave undocumented.
