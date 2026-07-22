# Derived datasets: column dictionary

This folder contains **generated/merged CSVs** created from the raw MATLAB exports.

- Behavior merge script: `code/merge_behavior.py` (raw `.mat` → `behavior_all.csv` + `behavior_info.csv`)
- Eye-tracking merge script: `code/merge_eyetracking.py` (raw `.mat` → `eyetracking_all.csv`)
- Eye-tracking recovery script: `code/recover_eyetracking_from_edf.py` (raw `.edf` → `eyetracking_all_recovered.csv`)
- Raw `.mat` files live under `data/raw/behavior/` and `data/raw/eyetracking/`.

## Which eye-tracking file to use

Two merged eye-tracking tables are shipped, with **identical columns and row count**:

- **`eyetracking_all_recovered.csv` — the canonical analysis input.** Every analysis
  script and figure in this release reads this file. Use it to reproduce the paper.
- **`eyetracking_all.csv` — the original export, kept for transparency.** Reproduces the
  earlier, pre-recovery numbers.

**Why a recovered file exists.** The original EyeLink→MATLAB export
(`vs_vol_eyedata.m`) wrote a trial's gaze summary only when at least one *new* fixation
began inside the fixation-cross window (`fNfix > 0 && sNfix > 0`). An observer who simply
held fixation from the inter-trial interval produced no new fixation event in that window,
so the trial's real search fixations were discarded and the trial appeared as `snfix == 0`
in `eyetracking_all.csv`. `recover_eyetracking_from_edf.py` reconstructs the gaze measures
for those trials directly from the raw EDF files, exactly replicating the export's
`identify_fix_targets()` logic (it reproduces the exported values at ~100% on every
export-written trial, which validates the reconstruction). 4,380 trials are recovered
across the retained sample; the six gaze columns (`snfix`, `first_fix`, `tar_latency`,
`dist_latency`, `final_target_dwell_time`, `first_fix_latency`) are refilled and all other
columns are unchanged. See `results/report/trial_recovery_audit.md`,
`results/report/tar_latency_zero_sentinel_audit.md`, and the published-vs-masked-vs-recovered
comparisons printed by `recovered_contrasts_audit.py` / `recovered_first_saccade_audit.py`.

The raw EyeLink `.edf` files (~4.5 GB) are too large to ship here; the already-recovered
CSV is provided instead. To rebuild it, obtain the EDFs from the authors, place them in
`data/raw/eyetracking_edf/` (as `VP_s<sub>_exp<session>.edf`), and run
`code/recover_eyetracking_from_edf.py`.

The mapping below is grounded in how the analysis notebooks group/plot variables (e.g., factor names used for plot legends).

---

## 1) `behavior_all.csv`

Row = **one trial** (per subject × session).

Columns:

- `sub`
  - Subject ID (string), taken from `expInfo.name` in the `.mat` file (leading `'s'` stripped).

- `Volatility`
  - Session volatility condition.
  - Derived from `expInfo.exp_type`:
    - `1` → `high`
    - `2` → `low`

- `tar_pos`
  - Target position index as stored in the MATLAB trial matrix (`trials[:,0]`).

- `dist_pos`
  - Distractor position index (`trials[:,1]`).
  - `0` means **distractor absent**.

- `Abe_Pre`
  - Distractor presence factor used throughout the behavior plots.
  - Derived from `dist_pos`:
    - `0` → `absent`
    - `>0` → `present`

- `correct`
  - Accuracy flag (from MATLAB `trials[:,11]`).
  - Used in the notebook as error rate via `1 - mean(correct)`.

- `rt`
  - Response time (from MATLAB `trials[:,14]`).
  - In the behavior notebook this is treated as **milliseconds** already (plotted with ~900–1200 range).

- `Dist_repe`
  - Distractor-location repetition counter within a distractor-present subsequence.
  - Logic (from merge notebook):
    - If `dist_pos == 0`: `Dist_repe = 0` and counter resets.
    - Else: counter increments 1,2,3,… for consecutive distractor-present trials.
  - In `behavior_vola_formal...ipynb`, analyses usually restrict to `< 5` (so 0–4).

- `dist_attendance`
  - Inter-trial transition type between trial *n-1* and trial *n* based on distractor presence.
  - Uses the **presence/absence** state only (not location):
    - `PP`: present → present
    - `AP`: absent → present
    - `PA`: present → absent
    - `AA`: absent → absent

- `dist_switch`
  - Coarser switch factor derived from `dist_attendance`:
    - `non_switch` if `dist_attendance` in `{PP, AA}`
    - `switch` if `dist_attendance` in `{AP, PA}`

- `coincident`
  - Switch-cost control indicating whether the **target on trial n** appears at the **previous distractor location** when switching from present→absent.
  - Values:
    - `coincident`: `dist_pos[n-1] > 0`, `dist_pos[n]==0`, and `tar_pos[n] == dist_pos[n-1]`
    - `non-coincident`: same but `tar_pos[n] != dist_pos[n-1]`
    - `none`: all other trials

---

## 2) `behavior_info.csv`

Row = **one subject × session** entry.

- `sub`: subject id
- `age`: age
- `gender`: sex
- `volatility`: numeric session code from MATLAB (`exp_type`; 1=high, 2=low)
- `question`: awareness question response (`u`), string-cleaned

---

## 3) `eyetracking_all.csv`

Row = **one trial** (per subject × session), with eye-tracking metrics.

### 3.1 Core identifiers / session metadata

- `sub`: subject id (`expInfo.name`)
- `age`: age (`expInfo.age`)
- `sex`: sex (`expInfo.sex`)
- `session`: numeric session code (`expInfo.exp_type`; 1=high, 2=low)
- `volatility`: string factor derived from `session`:
  - `1` → `high`
  - `2` → `low`
- `order`: counterbalancing order derived from `expInfo.para` parity:
  - odd → `highfirst`
  - even → `lowfirst`

- `trialnum`: 0-based trial index within the session file

### 3.2 Task / stimulus / response fields (from MATLAB `trials`)

These are carried over directly from the converted eye-tracking `.mat` files (see `readEyeData` in the merge notebook):

- `tar_pos`, `dist_pos`: target/distractor position indices in the design
  - `dist_pos == 0` means distractor absent
- `tar_updown`, `dist_updown`: notch position (upper/lower) codes
- `tar_pos_real`, `dist_pos_real`: “real” (pixel/angle-mapped) positions
- `ncoinc`: coincidence marker from MATLAB export (separate from our derived `coinc` below)
- `seqlength`, `seqcount`: Markov/subsequence bookkeeping from the generator
- `resp_key`: response key code
- `correct`: correctness flag
- `resptime`, `disptime`, `rt`: timing variables
  - `outlier` is derived from `rt` (see below)
- `marker`: trial marker code

### 3.3 Eye-movement summary metrics (used in `Eyetracking_ana_v5...ipynb`)

- `snfix`
  - Total number of fixations (used in plots titled “Total number of fixations”).

- `first_fix`
  - Categorical label of where the **first fixation/saccade** landed.
  - Derived in the analysis notebook from numeric codes:
    - `0` → `Non-target`
    - `1` → `Target`
    - else → `Dist`

- `tar_latency`
  - Target latency (time to target-directed saccade / acquisition; used in “Target latency” plots).

- `dist_latency`
  - Distractor latency.

- `first_fix_latency`
  - Latency of the first fixation (often analysed separately for trials where `first_fix == Target` vs `Dist`).

- `ftfixdur`
  - Dwell duration on the final target fixation.

- `fdfixdur`
  - Dwell duration on the first distractor fixation.

- `final_target_dwell_time`
  - Dwell time of the final fixation on the target (explicitly plotted in the eyetracking analysis notebook).

- `final_target_resp_time`
  - Response time relative to the final target fixation / related end-of-trial timing.

Additional fixation counts/durations (present in the file but not always used in every plot):
- `tnfix`, `dnfix`, `mtfixdur`, `mdfixdur`, `first_fix_ind`, `first_fix_dur`, `tar_fix_type`, `first_tar_fix_dur`

### 3.4 Derived factors for repetition / switching (match notebook conventions)

- `outlier`
  - Derived from `rt`:
    - `1` if `rt < 0.15` or `rt > 4`
    - else `0`

- `dist_rep`
  - Distractor repetition counter across consecutive distractor-present trials:
    - increments 1,2,3,… when `dist_pos > 0`
    - resets to 0 when `dist_pos == 0`
  - In `Eyetracking_ana_v5...ipynb` most analyses restrict `dist_rep < 5`.

- `ndist_rep`
  - Number of consecutive distractor-absent trials (counter that resets when distractor appears).

- `dist_present`
  - Presence factor:
    - `Present` if `dist_pos > 0`
    - `Absent` if `dist_pos == 0`

- `dist_attendance`
  - Inter-trial switch type (same meaning as in behavior): `PP`, `AP`, `PA`, `AA`.

- `dist_switch`
  - Coarse switch factor:
    - `non_switch` if `PP` or `AA`
    - `switch` if `AP` or `PA`

- `coinc`
  - Derived coincidence label (used as a control):
    - `Coincident` if `tar_pos[n] == dist_pos[n-1]`
    - else `Non-coincident`

- `ldrep`
  - Lagged distractor repetition: `dist_rep.shift(1)`.

---

## Notes / caveats

- **Units:** behavior `rt` is treated as ms in the behavior notebook; eye-tracking analyses often convert `rt` to ms via `(x*1000)` when aggregating.
- **Position coding:** `tar_pos` / `dist_pos` are numeric indices; the mapping to actual screen coordinates is in the experimental MATLAB code (not reconstructed here).
- **Switch coding:** `dist_attendance` is purely present/absent state across trials; it does not encode location changes.

