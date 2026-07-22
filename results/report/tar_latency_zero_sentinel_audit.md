# `tar_latency == 0` sentinel audit (2026-07-17)

## 1. `tar_latency == 0` encodes 'no eye data', not a 0 ms latency

- `tar_latency == 0` on **7,497 trials**.
- Agreement between `tar_latency == 0` and `snfix == 0` (no search fixation recorded): **99.99%**.
- `first_fix` on those trials: {'Non-target': 7493, 'Target': 4} — i.e. they are coded `Non-target` despite no fixation existing.
- Non-zero target latencies begin at ~202 ms (1st percentile); 0 is separated from the empirical distribution by a clean gap, confirming a sentinel rather than a fast tail.

`clean_eyedata()` (`analyze_eyetracking.py:90-92`) maps negative latencies to NaN but leaves zeros; the aggregation then takes `tar_latency: 'mean'` (`analyze_eyetracking.py:197`), averaging them in as 0 ms.

## 2. These are tracking failures, not saccade-free target detection

- RT is **slower** on no-fixation trials: +91 ms, paired t(23) = +2.13, p = 0.044. Saccade-free detection would be *faster*; tracking loss is slower.
- Accuracy is normal on those trials (96.0% vs 97.5%) — observers were performing the task.
- For subject 7's high-volatility session they arrive in runs of up to **21 consecutive trials**, consistent with calibration/tracker loss.

## 3. Per-subject eye-data loss (% of trials, by session)

| sub | no-fix high | no-fix low | worst | high−low | unusable-latency worst | excluded |
|---|---|---|---|---|---|---|
| 7 | 51.0 | 15.3 | 51.0 | +35.8 | 85.0 | **yes** |
| 5 | 24.6 | 41.5 | 41.5 | -16.9 | 75.1 |  |
| 22 | 6.0 | 40.9 | 40.9 | -34.9 | 57.9 |  |
| 20 | 32.2 | 39.3 | 39.3 | -7.2 | 59.5 |  |
| 16 | 13.0 | 28.1 | 28.1 | -15.1 | 34.6 |  |
| 18 | 16.9 | 20.4 | 20.4 | -3.5 | 32.2 |  |
| 19 | 0.3 | 14.0 | 14.0 | -13.7 | 47.0 |  |
| 14 | 13.9 | — | 13.9 | — | 27.4 | **yes** |
| 2 | 3.7 | 13.4 | 13.4 | -9.7 | 47.5 |  |
| 4 | 12.4 | 13.2 | 13.2 | -0.8 | 20.8 |  |
| 1 | 12.7 | 9.5 | 12.7 | +3.2 | 32.2 |  |
| 10 | 0.3 | 12.6 | 12.6 | -12.2 | 29.3 |  |
| 24 | 3.4 | 11.3 | 11.3 | -7.9 | 28.1 |  |
| 9 | 10.4 | 9.7 | 10.4 | +0.7 | 45.5 |  |
| 11 | 7.4 | 5.1 | 7.4 | +2.4 | 30.1 |  |
| 21 | 6.7 | 4.0 | 6.7 | +2.7 | 11.7 |  |
| 6 | 3.2 | 4.8 | 4.8 | -1.6 | 22.1 |  |
| 13 | 4.1 | 1.3 | 4.1 | +2.8 | 6.9 |  |
| 8 | 1.0 | 3.3 | 3.3 | -2.4 | 37.9 |  |
| 3 | 2.5 | 3.2 | 3.2 | -0.7 | 16.9 |  |
| 15 | 0.8 | 0.8 | 0.8 | +0.1 | 24.9 |  |
| 17 | 0.8 | — | 0.8 | — | 2.0 | **yes** |
| 12 | 0.2 | 0.4 | 0.4 | -0.2 | 20.5 |  |
| 23 | 0.1 | 0.3 | 0.3 | -0.2 | 31.7 |  |

Subject 7 is **rank 1 of 22 complete subjects** on worst-session data loss (51.0%, next-worst subject 5 at 41.5%), and rank 1 on |high − low| imbalance (+35.8 pp; every other complete subject lies between -34.9 and +3.2).

A rule such as *'exclude any subject with > 45% of trials lacking a recorded search fixation in either session'* selects exactly `[7]` among complete subjects, and combined with the completeness failure of 14 and 17 reproduces the manuscript set `[7, 14, 17]`. **This is a post-hoc reconstruction: it shows a defensible criterion exists, not that it was the one applied.**

## 4. Impact on the distractor-absent primary family (n = 21)

| measure | zeros kept (manuscript) | zeros as missing |
|---|---|---|
| Error rate (pp) | Δ = -0.9, t(20) = -2.46, p = 0.023 | Δ = -0.9, t(20) = -2.46, p = 0.023 |
| Target latency (ms) | Δ = +31.1, t(20) = +2.64, p = 0.016 | Δ = +8.9, t(20) = +0.52, p = 0.607 |
| Total fixations | Δ = +0.3, t(20) = +2.75, p = 0.012 | Δ = +0.3, t(20) = +2.75, p = 0.012 |
| Final-target dwell (ms) | Δ = +96.0, t(20) = +2.46, p = 0.023 | Δ = +72.7, t(20) = +2.07, p = 0.052 |
| Capture, pooled (pp) | Δ = +5.7, t(20) = +2.74, p = 0.013 | Δ = +4.5, t(20) = +2.12, p = 0.047 |

Present-trial capture is computed over 10.6% of trials that have no recorded fixation yet are counted as `Non-target`, diluting the capture proportion.

## 5. Reading

1. **Error rate and fixation count are unaffected** — they do not read the latency field, and for `snfix` the zeros are the datum rather than a sentinel.

2. **The distractor-absent target-latency effect does not survive correct handling.** +31 ms, p = .016 becomes +9 ms, p = .607 when trials with no recorded fixation are treated as missing. The reported effect is carried by the sentinel: session-asymmetric data loss (retained subjects lose a mean of 5.5 pp more trials in the low-volatility session) pulls the low-volatility mean toward zero and manufactures a positive high − low difference.

3. **Final-target dwell (p = .023 → .052) and capture (p = .013 → .047) weaken but do not invert.** The direction of both is preserved.

4. **Subject 7's exclusion and this bug are the same finding seen twice.** Subject 7 is the subject whose data the sentinel damages most, which is why restoring them moved the target-latency p-value. Fixing the sentinel makes the exclusion question moot for that measure: the effect is absent at n = 21 and n = 22 alike.

5. **Recommended sequence.** Fix the sentinel first (mask `tar_latency == 0`/`snfix == 0` to NaN in `clean_eyedata`), then re-derive the primary family, and only then decide the subject-7 question — which by then affects no reported p-value. The target-latency claim in §3 and the response letter's primary-family table both need revision either way.
