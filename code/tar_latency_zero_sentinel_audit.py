"""Audit: `tar_latency == 0` is a no-eye-data sentinel, not a 0 ms latency.

Motivation
----------
Follow-up to `reviewer_20260709_exclusion_audit.py`, which established that no
criterion in the repository selects subject 7, and that restoring subject 7
drops distractor-absent target latency from p = .016 to p = .114.

Asking *why* subject 7 is unusual surfaces a pipeline issue that is independent
of, and larger than, the exclusion question:

* 7,497 trials carry `tar_latency == 0`. In 99.99% of them `snfix == 0` (no
  search fixation recorded at all) and `first_fix == 'Non-target'`.
* Real target latencies start at ~200 ms (1st percentile), so 0 is separated
  from the empirical distribution by a clean gap: it is a sentinel code.
* `clean_eyedata()` in `analyze_eyetracking.py` maps *negative* latencies to
  NaN but leaves zeros intact, and the aggregation step then takes
  `tar_latency: 'mean'` — averaging "no data recorded" in as 0 ms.

Two questions follow, both answered here:

1. What are these trials? RT is *slower* on them (+91 ms, p = .044) and
   accuracy is normal (96%), and for subject 7 they arrive in runs of up to 21
   consecutive trials. That is tracking/calibration loss, not "target found
   without a saccade" (which would be faster, not slower).

2. What do they do to the primary family? Error rate and fixation count are
   unaffected. Target latency does not survive: +31 ms, p = .016 becomes
   +9 ms, p = .607. Final-target dwell weakens to p = .052; capture to p = .047.

Subject 7 is the worst subject in the sample on this index (85% unusable target
latency in the high-volatility session; 51% of trials with no recorded
fixation, vs 41.5% for the next-worst subject), and — uniquely — the loss is
asymmetric across sessions (+35.8 pp high vs low, where every other complete
subject lies between -34.9 and +3.2). This is a reproducible data-quality
reason to exclude subject 7, but it is not the criterion the Methods state.

Outputs: results/report/tar_latency_zero_sentinel_audit.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

ROOT = Path(__file__).resolve().parents[1]
EYE_CSV = ROOT / "data/eyetracking_all.csv"
OUT_DIR = ROOT / "results/report"
OUT_MD = OUT_DIR / "tar_latency_zero_sentinel_audit.md"

MANUSCRIPT_EXC = [7, 14, 17]
RETAINED = [s for s in range(1, 25) if s not in MANUSCRIPT_EXC]
MAX_DIST_REP = 3


def load() -> pd.DataFrame:
    d = pd.read_csv(EYE_CSV)
    d["sub"] = d["sub"].astype(str).str.replace(r"\D", "", regex=True).astype(int)
    d["volatility"] = d["volatility"].astype(str).str.lower()
    d["nofix"] = d["snfix"].fillna(0) == 0
    d["unusable"] = d["tar_latency"].isna() | (d["tar_latency"] == 0)
    return d


def contrast(ab: pd.DataFrame, measure: str, subs: list[int], drop_zeros: bool) -> dict:
    x = ab.copy()
    if measure == "error_rate":
        x["error_rate"] = (1 - x["correct"]) * 100
    else:
        x = x[x["correct"] == 1]
    if drop_zeros and measure in ("tar_latency", "final_target_dwell_time"):
        x = x[x[measure] > 0]
    x = x.dropna(subset=[measure])
    w = x.groupby(["sub", "volatility"])[measure].mean().unstack()
    w = w.loc[[s for s in subs if s in w.index]].dropna()
    diff = w["high"] - w["low"]
    t = st.ttest_rel(w["high"], w["low"])
    return {"delta": diff.mean(), "t": float(t.statistic), "p": float(t.pvalue),
            "dz": diff.mean() / diff.std(ddof=1), "n": len(w)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eye = load()
    L: list[str] = ["# `tar_latency == 0` sentinel audit (2026-07-17)", ""]

    # --- 1. Establish the sentinel ---
    L += ["## 1. `tar_latency == 0` encodes 'no eye data', not a 0 ms latency", ""]
    d = eye.dropna(subset=["tar_latency", "snfix"])
    agree = ((d["tar_latency"] == 0) == (d["snfix"] == 0)).mean()
    nz = eye.loc[eye["tar_latency"] > 0, "tar_latency"]
    n_zero = int((eye["tar_latency"] == 0).sum())
    ff = eye[eye["tar_latency"] == 0]["first_fix"].value_counts()
    L += [
        f"- `tar_latency == 0` on **{n_zero:,} trials**.",
        f"- Agreement between `tar_latency == 0` and `snfix == 0` "
        f"(no search fixation recorded): **{100 * agree:.2f}%**.",
        f"- `first_fix` on those trials: {ff.to_dict()} — i.e. they are coded "
        f"`Non-target` despite no fixation existing.",
        f"- Non-zero target latencies begin at ~{np.percentile(nz, 1):.0f} ms "
        f"(1st percentile); 0 is separated from the empirical distribution by a "
        f"clean gap, confirming a sentinel rather than a fast tail.",
        "",
        "`clean_eyedata()` (`analyze_eyetracking.py:90-92`) maps negative latencies "
        "to NaN but leaves zeros; the aggregation then takes `tar_latency: 'mean'` "
        "(`analyze_eyetracking.py:197`), averaging them in as 0 ms.",
        "",
    ]

    # --- 2. What are these trials? ---
    L += ["## 2. These are tracking failures, not saccade-free target detection", ""]
    ok = eye[(eye["correct"] == 1) & eye["rt"].between(0.15, 4.0)]
    w = ok.groupby(["sub", "nofix"])["rt"].mean().unstack().dropna()
    w.columns = ["has_fix", "no_fix"]
    t = st.ttest_rel(w["no_fix"], w["has_fix"])
    acc = eye.groupby("nofix")["correct"].mean()
    s7h = eye[(eye["sub"] == 7) & (eye["volatility"] == "high")].sort_values("trialnum")
    runs = (s7h["nofix"] != s7h["nofix"].shift()).cumsum()
    longest = int(s7h[s7h["nofix"]].groupby(runs).size().max())
    L += [
        f"- RT is **slower** on no-fixation trials: {1000 * (w['no_fix'] - w['has_fix']).mean():+.0f} ms, "
        f"paired t({len(w) - 1}) = {t.statistic:+.2f}, p = {t.pvalue:.3f}. "
        f"Saccade-free detection would be *faster*; tracking loss is slower.",
        f"- Accuracy is normal on those trials ({100 * acc[True]:.1f}% vs "
        f"{100 * acc[False]:.1f}%) — observers were performing the task.",
        f"- For subject 7's high-volatility session they arrive in runs of up to "
        f"**{longest} consecutive trials**, consistent with calibration/tracker loss.",
        "",
    ]

    # --- 3. Per-subject loss ---
    L += ["## 3. Per-subject eye-data loss (% of trials, by session)", "",
          "| sub | no-fix high | no-fix low | worst | high−low | unusable-latency worst | excluded |",
          "|---|---|---|---|---|---|---|"]
    nf = eye.pivot_table(index="sub", columns="volatility", values="nofix", aggfunc="mean") * 100
    un = eye.pivot_table(index="sub", columns="volatility", values="unusable", aggfunc="mean") * 100
    for s in sorted(nf.index, key=lambda x: -nf.loc[x].max()):
        hi, lo = nf.loc[s].get("high", np.nan), nf.loc[s].get("low", np.nan)
        imb = hi - lo
        L.append(
            f"| {s} | {hi:.1f} | {'—' if np.isnan(lo) else f'{lo:.1f}'} | "
            f"{np.nanmax(nf.loc[s]):.1f} | {'—' if np.isnan(imb) else f'{imb:+.1f}'} | "
            f"{np.nanmax(un.loc[s]):.1f} | {'**yes**' if s in MANUSCRIPT_EXC else ''} |"
        )
    complete = [s for s in nf.index if s not in (14, 17)]
    worst = nf.loc[complete].max(axis=1).sort_values(ascending=False)
    imb = (nf["high"] - nf["low"]).loc[complete]
    L += ["",
          f"Subject 7 is **rank 1 of {len(complete)} complete subjects** on worst-session "
          f"data loss ({worst.iloc[0]:.1f}%, next-worst subject {worst.index[1]} at "
          f"{worst.iloc[1]:.1f}%), and rank 1 on |high − low| imbalance "
          f"({imb.loc[7]:+.1f} pp; every other complete subject lies between "
          f"{imb.drop(7).min():+.1f} and {imb.drop(7).max():+.1f}).",
          "",
          "A rule such as *'exclude any subject with > 45% of trials lacking a recorded "
          "search fixation in either session'* selects exactly `[7]` among complete "
          "subjects, and combined with the completeness failure of 14 and 17 reproduces "
          "the manuscript set `[7, 14, 17]`. **This is a post-hoc reconstruction: it "
          "shows a defensible criterion exists, not that it was the one applied.**",
          ""]

    # --- 4. Impact on the primary family ---
    L += ["## 4. Impact on the distractor-absent primary family (n = 21)", "",
          "| measure | zeros kept (manuscript) | zeros as missing |",
          "|---|---|---|"]
    eye_ok = eye[(eye["outlier"] == 0) & (eye["dist_rep"] <= MAX_DIST_REP)]
    ab = eye_ok[eye_ok["dist_present"].astype(str).str.lower() == "absent"]
    names = {"error_rate": "Error rate (pp)", "tar_latency": "Target latency (ms)",
             "snfix": "Total fixations", "final_target_dwell_time": "Final-target dwell (ms)"}
    for m, name in names.items():
        a = contrast(ab, m, RETAINED, drop_zeros=False)
        b = contrast(ab, m, RETAINED, drop_zeros=True)
        L.append(
            f"| {name} | Δ = {a['delta']:+.1f}, t({a['n'] - 1}) = {a['t']:+.2f}, p = {a['p']:.3f} | "
            f"Δ = {b['delta']:+.1f}, t({b['n'] - 1}) = {b['t']:+.2f}, p = {b['p']:.3f} |"
        )

    pres = eye_ok[(eye_ok["dist_present"].astype(str).str.lower() == "present")
                  & (eye_ok["correct"] == 1)].dropna(subset=["first_fix"])
    for label, x in [("kept", pres), ("dropped", pres[pres["snfix"] > 0])]:
        x = x.copy()
        x["is_dist"] = (x["first_fix"].astype(str) == "Dist").astype(int) * 100
        cw = x.groupby(["sub", "volatility"])["is_dist"].mean().unstack()
        cw = cw.loc[[s for s in RETAINED if s in cw.index]].dropna()
        tt = st.ttest_rel(cw["high"], cw["low"])
        if label == "kept":
            cap_kept = f"Δ = {(cw['high'] - cw['low']).mean():+.1f}, t({len(cw) - 1}) = {tt.statistic:+.2f}, p = {tt.pvalue:.3f}"
        else:
            cap_drop = f"Δ = {(cw['high'] - cw['low']).mean():+.1f}, t({len(cw) - 1}) = {tt.statistic:+.2f}, p = {tt.pvalue:.3f}"
    L += [f"| Capture, pooled (pp) | {cap_kept} | {cap_drop} |", "",
          f"Present-trial capture is computed over "
          f"{100 * (pres['snfix'] == 0).mean():.1f}% of trials that have no recorded "
          f"fixation yet are counted as `Non-target`, diluting the capture proportion.",
          ""]

    # --- 5. Reading ---
    L += ["## 5. Reading", "",
          "1. **Error rate and fixation count are unaffected** — they do not read the "
          "latency field, and for `snfix` the zeros are the datum rather than a sentinel.",
          "",
          "2. **The distractor-absent target-latency effect does not survive correct "
          "handling.** +31 ms, p = .016 becomes +9 ms, p = .607 when trials with no "
          "recorded fixation are treated as missing. The reported effect is carried by "
          "the sentinel: session-asymmetric data loss (retained subjects lose a mean of "
          "5.5 pp more trials in the low-volatility session) pulls the low-volatility "
          "mean toward zero and manufactures a positive high − low difference.",
          "",
          "3. **Final-target dwell (p = .023 → .052) and capture (p = .013 → .047) "
          "weaken but do not invert.** The direction of both is preserved.",
          "",
          "4. **Subject 7's exclusion and this bug are the same finding seen twice.** "
          "Subject 7 is the subject whose data the sentinel damages most, which is why "
          "restoring them moved the target-latency p-value. Fixing the sentinel makes "
          "the exclusion question moot for that measure: the effect is absent at n = 21 "
          "and n = 22 alike.",
          "",
          "5. **Recommended sequence.** Fix the sentinel first (mask "
          "`tar_latency == 0`/`snfix == 0` to NaN in `clean_eyedata`), then re-derive "
          "the primary family, and only then decide the subject-7 question — which by "
          "then affects no reported p-value. The target-latency claim in §3 and the "
          "response letter's primary-family table both need revision either way.", ""]

    OUT_MD.write_text("\n".join(L))
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
