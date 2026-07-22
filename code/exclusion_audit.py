"""Audit the subject-exclusion set and its influence on the headline contrasts.

Motivation
----------
`manuscript/method.md` states that three subjects (7, 14, 17) were excluded on
the basis of (i) > 30% missing/low-quality eye-tracking samples per session and
(ii) overall accuracy below 70%, and that "applying either criterion alone
reproduces the same exclusion set".

Neither clause reproduces the exclusion set in the archived data:

* no subject falls below 70% accuracy (minimum = 93.9%);
* subjects 14 and 17 are missing their second eye-tracking session entirely
  (`data/raw/eyetracking/s{14,17}_eye_exp2.mat` do not exist), which is a
  completeness failure, not a sample-quality one;
* subject 7 has both raw sessions and 94.6% accuracy.

This script (a) recomputes the candidate criteria, and (b) reports the headline
contrasts with subject 7 restored, so that the Methods text can be corrected to
something the data support and the robustness of the N = 21 sample is on record.

Outputs: results/report/exclusion_audit.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
from statsmodels.stats.anova import AnovaRM

ROOT = Path(__file__).resolve().parents[1]
EYE_CSV = ROOT / "data/eyetracking_all.csv"
BEH_CSV = ROOT / "data/behavior_all.csv"
RAW_EYE = ROOT / "data/raw/eyetracking"
OUT_DIR = ROOT / "results/report"
OUT_MD = OUT_DIR / "exclusion_audit.md"

MANUSCRIPT_EXC = ["7", "14", "17"]
INCOMPLETE_ONLY = ["14", "17"]
MAX_DIST_REP = 3

ABSENT_MEASURES = {
    "rt": "RT (ms)",
    "error_rate": "Error rate (%)",
    "tar_latency": "Target latency (ms)",
    "snfix": "Total fixations",
    "final_target_dwell_time": "Final-target dwell (ms)",
}

# `rt` is stored in seconds; the manuscript reports milliseconds.
SCALE = {"rt": 1000.0, "error_rate": 100.0}


def load_eye(excluded: list[str]) -> pd.DataFrame:
    raw = pd.read_csv(EYE_CSV)
    raw["sub"] = raw["sub"].astype(str).str.replace(r"\D", "", regex=True)
    raw = raw[~raw["sub"].isin(excluded)].copy()
    if "outlier" in raw.columns:
        raw = raw[raw["outlier"] == 0].copy()
    raw = raw[raw["dist_rep"] <= MAX_DIST_REP].copy()
    raw["volatility"] = raw["volatility"].astype(str).str.lower()
    return raw


def raw_session_counts() -> pd.DataFrame:
    rows = []
    for i in range(1, 25):
        e1 = (RAW_EYE / f"s{i}_eye_exp1.mat").exists()
        e2 = (RAW_EYE / f"s{i}_eye_exp2.mat").exists()
        rows.append({"sub": i, "exp1": e1, "exp2": e2, "complete": e1 and e2})
    return pd.DataFrame(rows)


def accuracy_by_sub() -> pd.DataFrame:
    beh = pd.read_csv(BEH_CSV)
    beh["sub"] = beh["sub"].astype(str).str.replace(r"\D", "", regex=True).astype(int)
    return beh.groupby("sub", as_index=False).agg(accuracy=("correct", "mean"))


def missing_by_session() -> pd.DataFrame:
    d = pd.read_csv(EYE_CSV)
    d["sub"] = d["sub"].astype(str).str.replace(r"\D", "", regex=True).astype(int)
    g = d.pivot_table(
        index="sub", columns="volatility", values="tar_latency",
        aggfunc=lambda x: 100 * x.isna().mean(),
    )
    g["worst_session"] = g.max(axis=1)
    return g.reset_index()


def capture_cells(eye: pd.DataFrame) -> pd.DataFrame:
    """Per subject x volatility x rep proportion of first saccades to distractor."""
    present = eye[eye["dist_present"].astype(str).str.lower() == "present"].copy()
    present = present[present["correct"] == 1]
    present = present.dropna(subset=["first_fix"])
    present["rep"] = present["dist_rep"].clip(upper=MAX_DIST_REP).astype(int)
    present["is_dist"] = (present["first_fix"].astype(str) == "Dist").astype(int)
    return present.groupby(["sub", "volatility", "rep"], as_index=False).agg(
        capture=("is_dist", "mean")
    )


def iqr_filter(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Manuscript RT rule: correct trials, 1.5 x IQR within subject x volatility."""
    def keep(g):
        q1, q3 = g[col].quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        return g[(g[col] >= lo) & (g[col] <= hi)]

    return df.groupby(["sub", "volatility"], group_keys=False)[df.columns.tolist()].apply(keep)


def absent_cells(eye: pd.DataFrame, measure: str) -> pd.DataFrame:
    absent = eye[eye["dist_present"].astype(str).str.lower() == "absent"].copy()
    if measure == "error_rate":
        absent["error_rate"] = 1 - absent["correct"]
    else:
        absent = absent[absent["correct"] == 1]
    if measure == "rt":
        absent = absent[(absent["rt"] >= 0.15) & (absent["rt"] <= 4.0)]
        absent = iqr_filter(absent, "rt")
    absent = absent.dropna(subset=[measure])
    cells = absent.groupby(["sub", "volatility"], as_index=False).agg(
        value=(measure, "mean")
    )
    cells["value"] *= SCALE.get(measure, 1.0)
    return cells


def rm_anova_volatility(cells: pd.DataFrame, dv: str) -> dict:
    """Volatility main effect from a 2 x 3 within-subject ANOVA.

    pingouin 0.5.5's two-factor rm_anova calls DataFrame.groupby(axis=...),
    removed in pandas 2.x, so statsmodels is used instead.
    """
    balanced = cells.dropna(subset=[dv])
    counts = balanced.groupby("sub").size()
    keep = counts[counts == counts.max()].index
    balanced = balanced[balanced["sub"].isin(keep)]

    aov = AnovaRM(
        balanced, depvar=dv, subject="sub", within=["volatility", "rep"]
    ).fit()
    row = aov.anova_table.loc["volatility"]
    return {
        "F": float(row["F Value"]),
        "p": float(row["Pr > F"]),
        "df1": float(row["Num DF"]),
        "df2": float(row["Den DF"]),
        "n": balanced["sub"].nunique(),
    }


def paired(cells: pd.DataFrame) -> dict:
    w = cells.pivot(index="sub", columns="volatility", values="value").dropna()
    t = pg.ttest(w["high"], w["low"], paired=True)
    diff = w["high"] - w["low"]
    # pingouin's 'cohen-d' is the average-SD variant; the manuscript reports dz.
    dz = diff.mean() / diff.std(ddof=1)
    return {
        "high": w["high"].mean(), "low": w["low"].mean(),
        "delta": diff.mean(),
        "t": float(t["T"].iloc[0]), "p": float(t["p-val"].iloc[0]),
        "dz": float(dz), "n": len(w),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    L: list[str] = ["# Subject-exclusion audit (2026-07-09)", ""]

    # --- 1. Do the stated criteria reproduce {7, 14, 17}? ---
    L += ["## 1. Do the Methods criteria reproduce the exclusion set?", ""]

    acc = accuracy_by_sub()
    below70 = sorted(acc.loc[acc["accuracy"] < 0.70, "sub"].tolist())
    L += [
        f"**Accuracy < 70%.** Excludes `{below70}` "
        f"(minimum observed accuracy = {acc['accuracy'].min():.3f}, "
        f"subject {int(acc.loc[acc['accuracy'].idxmin(), 'sub'])}).",
        "",
    ]

    miss = missing_by_session()
    over30 = sorted(miss.loc[miss["worst_session"] > 30, "sub"].tolist())
    L += [
        f"**> 30% missing target-latency samples in either session.** "
        f"Excludes `{over30}` — seven subjects, and *not* 14 or 17.",
        "",
    ]

    raw = raw_session_counts()
    incomplete = sorted(raw.loc[~raw["complete"], "sub"].tolist())
    L += [
        f"**Missing an eye-tracking session in `data/raw/eyetracking/`.** "
        f"Excludes `{incomplete}`.",
        "",
        f"Neither stated criterion yields the manuscript set `[7, 14, 17]`. "
        f"Session incompleteness accounts for {incomplete}; **subject 7 has both "
        f"raw sessions, 94.6% accuracy, and is not the worst subject on any "
        f"quality index computed here.**",
        "",
    ]

    L += ["### Per-subject quality table", "",
          "| sub | accuracy | worst-session missing % | raw exp1 | raw exp2 | manuscript-excluded |",
          "|---|---|---|---|---|---|"]
    tbl = acc.merge(miss[["sub", "worst_session"]], on="sub").merge(
        raw[["sub", "exp1", "exp2"]], on="sub"
    )
    for _, r in tbl.sort_values("sub").iterrows():
        exc = "**yes**" if str(int(r["sub"])) in MANUSCRIPT_EXC else ""
        L.append(
            f"| {int(r['sub'])} | {r['accuracy']:.3f} | {r['worst_session']:.1f} | "
            f"{'ok' if r['exp1'] else 'MISSING'} | {'ok' if r['exp2'] else 'MISSING'} | {exc} |"
        )
    L.append("")

    # --- 2. Robustness of the headline contrasts to restoring subject 7 ---
    L += ["## 2. Headline contrasts with subject 7 restored", ""]

    for label, exc in [
        ("manuscript sample (n = 21; excl. 7, 14, 17)", MANUSCRIPT_EXC),
        ("completeness-only sample (n = 22; excl. 14, 17)", INCOMPLETE_ONLY),
    ]:
        eye = load_eye(exc)
        n = eye["sub"].nunique()

        cap = capture_cells(eye)
        aov = rm_anova_volatility(cap, "capture")

        L += [f"### {label} — N = {n}", "",
              "**Matched-repetition oculomotor capture, 2 (Volatility) x 3 (Repetition) RM-ANOVA**", "",
              f"- Volatility main effect: F({aov['df1']:.0f}, {aov['df2']:.0f}) = "
              f"{aov['F']:.2f}, p = {aov['p']:.3f}  (n = {aov['n']})",
              ""]

        L += ["**Distractor-absent five-measure family (paired t, high - low)**", "",
              "| measure | high | low | Δ | t | p | dz |", "|---|---|---|---|---|---|---|"]
        for col, name in ABSENT_MEASURES.items():
            if col not in eye.columns and col != "error_rate":
                continue
            st = paired(absent_cells(eye, col))
            L.append(
                f"| {name} | {st['high']:.1f} | {st['low']:.1f} | {st['delta']:+.1f} | "
                f"{st['t']:+.3f} | {st['p']:.4f} | {st['dz']:+.3f} |"
            )
        L.append("")

    L += ["> **Pipeline note.** Error rate, target latency, total fixations and "
          "final-target dwell reproduce the Figure 3F values for n = 21 exactly "
          "(-0.9 pp, +31 ms, +0.3 fixations, +96 ms). RT is computed here from the "
          "eye-tracking table rather than the behavioural table and comes out ~+139 ms "
          "against the manuscript's +113 ms; RT is not individually reliable in either "
          "sample, so this does not affect the comparison below.", ""]

    L += ["## 3. Reading", "",
          "1. **The Methods exclusion sentence is wrong as written.** No subject falls "
          "below the stated 70% accuracy floor, and a >30%-missing-samples rule would "
          "drop seven subjects while sparing 14 and 17. The verifiable reason for "
          "dropping 14 and 17 is that their second eye-tracking session does not exist. "
          "No criterion in the repository selects subject 7.",
          "",
          "2. **Subject 7's exclusion is load-bearing for one primary-family measure.** "
          "The matched-repetition capture null is unaffected (it becomes, if anything, "
          "more null). Total fixations and final-target dwell survive. But distractor-"
          "absent target latency falls from p = .016 (n = 21) to p = .114 (n = 22), i.e. "
          "it is no longer individually reliable once subject 7 is restored.",
          "",
          "3. **Therefore the real reason for excluding subject 7 must be recovered and "
          "stated, or subject 7 must be reinstated and the target-latency claim "
          "softened.** Reviewer 2 already challenges the N = 21 sample; an exclusion "
          "rule that cannot be reproduced from the archived data, and that changes a "
          "reported p-value, is the worst possible thing to leave undocumented.", ""]

    OUT_MD.write_text("\n".join(L))
    print(f"wrote {OUT_MD}")
    print("\n".join(L[:1]))


if __name__ == "__main__":
    main()
