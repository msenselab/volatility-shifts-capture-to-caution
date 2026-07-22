"""Re-run the key contrasts on the recovered dataset vs. the three prior states.

States compared:
  PUBLISHED   : sentinel zeros averaged in as 0 ms       (eyetracking_all.csv, as-is)
  MASKED      : sentinel zeros treated as missing        (eyetracking_all.csv, snfix>0)
  RECOVERED   : dropped trials rebuilt from raw EDF       (eyetracking_all_recovered.csv)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as st
from statsmodels.stats.anova import AnovaRM

ROOT = Path(__file__).resolve().parents[1]
RETAINED = [s for s in range(1, 25) if s not in (7, 14, 17)]


def prep(path):
    d = pd.read_csv(path)
    d["sub"] = d["sub"].astype(str).str.replace(r"\D", "", regex=True).astype(int)
    d["volatility"] = d["volatility"].astype(str).str.lower()
    return d[d["sub"].isin(RETAINED) & (d["outlier"] == 0)].copy()


def paired(d, measure, dist_state, mask_zero, dist_rep_max=3):
    x = d[d["dist_rep"] <= dist_rep_max]
    x = x[x["dist_present"].astype(str).str.lower() == dist_state]
    if measure == "error_rate":
        x = x.assign(error_rate=(1 - x["correct"]) * 100)
    else:
        x = x[x["correct"] == 1]
        if mask_zero and measure in ("tar_latency", "final_target_dwell_time"):
            x = x[x[measure] > 0]
    x = x.dropna(subset=[measure])
    w = x.groupby(["sub", "volatility"])[measure].mean().unstack().dropna()
    diff = w["high"] - w["low"]
    t = st.ttest_rel(w["high"], w["low"])
    return dict(delta=diff.mean(), t=float(t.statistic), p=float(t.pvalue),
                dz=diff.mean() / diff.std(ddof=1), n=len(w))


def capture(d, mask_nofix):
    x = d[(d["dist_present"].astype(str).str.lower() == "present") &
          (d["correct"] == 1) & (d["dist_rep"] <= 3)].dropna(subset=["first_fix"])
    if mask_nofix:
        x = x[x["snfix"] > 0]
    x = x.assign(cap=(x["first_fix"].astype(str) == "Dist").astype(float) * 100)
    w = x.groupby(["sub", "volatility"])["cap"].mean().unstack().dropna()
    diff = w["high"] - w["low"]
    t = st.ttest_rel(w["high"], w["low"])
    return dict(delta=diff.mean(), t=float(t.statistic), p=float(t.pvalue), n=len(w))


def capture_rmanova(d, mask_nofix):
    x = d[(d["dist_present"].astype(str).str.lower() == "present") &
          (d["correct"] == 1) & (d["dist_rep"].between(1, 3))].dropna(subset=["first_fix"])
    if mask_nofix:
        x = x[x["snfix"] > 0]
    x = x.assign(cap=(x["first_fix"].astype(str) == "Dist").astype(float),
                 rep=x["dist_rep"].astype(int))
    cells = x.groupby(["sub", "volatility", "rep"], as_index=False)["cap"].mean()
    n = cells.groupby("sub").size()
    cells = cells[cells["sub"].isin(n[n == n.max()].index)]
    a = AnovaRM(cells, depvar="cap", subject="sub", within=["volatility", "rep"]).fit()
    r = a.anova_table.loc["volatility"]
    return dict(F=float(r["F Value"]), p=float(r["Pr > F"]), n=cells["sub"].nunique())


pub = prep(ROOT / "data/eyetracking_all.csv")
rec = prep(ROOT / "data/eyetracking_all_recovered.csv")

print("=" * 78)
print("DISTRACTOR-ABSENT FAMILY (n=21)")
print("=" * 78)
print(f"{'measure':<24}{'PUBLISHED':>17}{'MASKED':>17}{'RECOVERED':>17}")
for meas, lbl in [("tar_latency", "Target latency (ms)"),
                  ("final_target_dwell_time", "Final dwell (ms)"),
                  ("snfix", "Total fixations"),
                  ("error_rate", "Error rate (pp)")]:
    p = paired(pub, meas, "absent", mask_zero=False)
    m = paired(pub, meas, "absent", mask_zero=True)
    r = paired(rec, meas, "absent", mask_zero=False)
    def f(s): return f"{s['delta']:+.1f},p={s['p']:.3f}"
    print(f"{lbl:<24}{f(p):>17}{f(m):>17}{f(r):>17}")

print("\n" + "=" * 78)
print("OCULOMOTOR CAPTURE")
print("=" * 78)
cp, cm, cr = capture(pub, False), capture(pub, True), capture(rec, False)
print(f"pooled present:   PUBLISHED Δ={cp['delta']:+.1f} p={cp['p']:.4f} | "
      f"MASKED Δ={cm['delta']:+.1f} p={cm['p']:.4f} | RECOVERED Δ={cr['delta']:+.1f} p={cr['p']:.4f}")
ap, am, ar = capture_rmanova(pub, False), capture_rmanova(pub, True), capture_rmanova(rec, False)
print(f"matched-rep null: PUBLISHED F={ap['F']:.2f} p={ap['p']:.3f} | "
      f"MASKED F={am['F']:.2f} p={am['p']:.3f} | RECOVERED F={ar['F']:.2f} p={ar['p']:.3f}")

print("\n" + "=" * 78)
print("§3.7 FIRST-SACCADE LATENCY (absent, first-saccade destinations)")
print("=" * 78)
for meas, lbl in [("first_fix_latency", "all first saccades")]:
    # first_fix_latency was NOT reconstructed here (needs its own recovery); report pub/masked
    pass
print("(first_fix_latency recovery handled separately — see note)")
