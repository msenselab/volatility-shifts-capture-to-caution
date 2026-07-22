"""§3.7 / §S5 first-saccade latency: published vs masked vs recovered.

§3.7 (absent trials): first-saccade latency overall and decomposed by destination.
§S5 (present trials): Volatility x same-location run-position on first-saccade latency.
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
    d = d[d["sub"].isin(RETAINED) & (d["outlier"] == 0)].copy()
    d["nofix"] = d["snfix"].fillna(0) == 0
    return d


def paired(d, col, dist_state, dest=None, mask=False):
    x = d[(d["dist_present"].astype(str).str.lower() == dist_state) &
          (d["correct"] == 1) & (d["dist_rep"] <= 3)].copy()
    if dest is not None:
        x = x[x["first_fix"].astype(str) == dest]
    if mask:  # published pipeline only NaNs negatives; masked also drops 0/no-fix
        x = x[(x[col] > 0) & (~x["nofix"])]
    else:
        x = x[x[col] >= 0] if col == "first_fix_latency" else x  # published: <0 -> NaN
    x = x.dropna(subset=[col])
    w = x.groupby(["sub", "volatility"])[col].mean().unstack().dropna()
    diff = w["high"] - w["low"]
    t = st.ttest_rel(w["high"], w["low"])
    return dict(delta=diff.mean(), t=float(t.statistic), p=float(t.pvalue), n=len(w))


def rp_interaction(d, mask=False):
    x = d[(d["dist_present"].astype(str).str.lower() == "present") &
          (d["correct"] == 1) & (d["dist_rep"].between(1, 3))].copy()
    if mask:
        x = x[(x["first_fix_latency"] > 0) & (~x["nofix"])]
    else:
        x = x[x["first_fix_latency"] >= 0]
    x = x.dropna(subset=["first_fix_latency"])
    cells = x.groupby(["sub", "volatility", "dist_rep"], as_index=False)["first_fix_latency"].mean()
    n = cells.groupby("sub").size()
    cells = cells[cells["sub"].isin(n[n == n.max()].index)]
    a = AnovaRM(cells, depvar="first_fix_latency", subject="sub",
               within=["volatility", "dist_rep"]).fit().anova_table
    return {t: (float(a.loc[t, "F Value"]), float(a.loc[t, "Pr > F"]))
            for t in ["volatility", "dist_rep", "volatility:dist_rep"]}


pub = prep(ROOT / "data/eyetracking_all.csv")
rec = prep(ROOT / "data/eyetracking_all_recovered.csv")

print("=" * 70)
print("§3.7 ABSENT-TRIAL FIRST-SACCADE LATENCY")
print("=" * 70)
print(f"{'contrast':<26}{'PUBLISHED':>14}{'MASKED':>14}{'RECOVERED':>14}")
for dest, lbl in [(None, "all first saccades"),
                  ("Target", "-> to target"),
                  ("Non-target", "-> to non-target item")]:
    p = paired(pub, "first_fix_latency", "absent", dest, mask=False)
    m = paired(pub, "first_fix_latency", "absent", dest, mask=True)
    r = paired(rec, "first_fix_latency", "absent", dest, mask=False)
    def f(s): return f"{s['delta']:+.0f},p={s['p']:.3f}"
    print(f"{lbl:<26}{f(p):>14}{f(m):>14}{f(r):>14}")

print("\n" + "=" * 70)
print("§S5 PRESENT-TRIAL Volatility x run-position on first-saccade latency")
print("=" * 70)
for tag, res in [("PUBLISHED", rp_interaction(pub, False)),
                 ("MASKED", rp_interaction(pub, True)),
                 ("RECOVERED", rp_interaction(rec, False))]:
    v, rp, ix = res["volatility"], res["dist_rep"], res["volatility:dist_rep"]
    print(f"  {tag:10s} vol F={v[0]:.2f} p={v[1]:.3f} | runpos F={rp[0]:.2f} p={rp[1]:.3f} "
          f"| interaction F={ix[0]:.2f} p={ix[1]:.3f}")
