"""Reproducible numerical QC for the 2026-07-21 reviewer-response audit.

This script does not alter manuscript sources. It independently reconstructs the
current five-measure distractor-absent family, the directional composite, and the
all-run-position pooled capture contrast from the data sources used by the current
figure script.

Output:
  results/report/revision_review_qc.md
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data"
OUT = ROOT / "results" / "report" / "revision_review_qc.md"
EXCLUDED = {"7", "14", "17"}
VOL_ORDER = ["low", "high"]


def load_behavior():
    d = pd.read_csv(DERIVED / "behavior_all.csv")
    d["sub"] = d["sub"].astype(str)
    d = d[~d["sub"].isin(EXCLUDED) & (d["Dist_repe"] <= 3)].copy()
    er = d[(d["rt"] > 0.150) & (d["rt"] < 4.000)].copy()
    rt = er[er["correct"] == 1].copy()
    q1, q3 = rt["rt"].quantile([0.25, 0.75])
    iqr = q3 - q1
    rt = rt[(rt["rt"] >= q1 - 1.5 * iqr) & (rt["rt"] <= q3 + 1.5 * iqr)].copy()
    rt["rt_ms"] = rt["rt"] * 1000
    return rt, er


def load_eye(capped=True):
    d = pd.read_csv(DERIVED / "eyetracking_all_recovered.csv")
    d["sub"] = d["sub"].astype(str).str.replace(r"\D", "", regex=True)
    d = d[~d["sub"].isin(EXCLUDED)].copy()
    for col in ["tar_latency", "dist_latency", "first_fix_latency"]:
        d.loc[d[col] < 0, col] = np.nan
    d = d[(d["outlier"] == 0) & (d["correct"] == 1)].copy()
    if capped:
        d = d[d["dist_rep"] <= 3].copy()
    return d


def wide_diff(data, value, vol_col="volatility"):
    wide = data.pivot(index="sub", columns=vol_col, values=value).reindex(columns=VOL_ORDER)
    return (wide["high"] - wide["low"]).dropna()


def summarize(diff):
    test = stats.ttest_1samp(diff, 0)
    return {
        "n": len(diff),
        "mean": float(diff.mean()),
        "sd": float(diff.std(ddof=1)),
        "dz": float(diff.mean() / diff.std(ddof=1)),
        "t": float(test.statistic),
        "p": float(test.pvalue),
    }


def hotelling_t2(matrix):
    x = np.asarray(matrix, dtype=float)
    n, p = x.shape
    mean = x.mean(axis=0)
    cov = np.cov(x, rowvar=False, ddof=1)
    t2 = float(n * mean @ np.linalg.inv(cov) @ mean)
    f = float((n - p) * t2 / (p * (n - 1)))
    pval = float(stats.f.sf(f, p, n - p))
    return t2, f, p, n - p, pval


def main():
    rt, er = load_behavior()
    eye = load_eye(capped=True)
    eye_abs = eye[eye["dist_present"].astype(str).str.lower().eq("absent")]

    panels = []
    rt_cell = rt[rt["Abe_Pre"].eq("absent")].groupby(
        ["sub", "Volatility"], as_index=False).agg(value=("rt_ms", "mean")
    ).rename(columns={"Volatility": "volatility"})
    panels.append(("RT (ms)", wide_diff(rt_cell, "value"), +1))

    er_cell = er[er["Abe_Pre"].eq("absent")].groupby(
        ["sub", "Volatility"], as_index=False
    ).agg(value=("correct", lambda s: 100 * (1 - s.mean()))).rename(
        columns={"Volatility": "volatility"}
    )
    panels.append(("Error rate (pp)", wide_diff(er_cell, "value"), -1))

    for label, col in [
        ("Target latency (ms)", "tar_latency"),
        ("Total fixations", "snfix"),
        ("Final-target dwell (ms)", "final_target_dwell_time"),
    ]:
        cell = eye_abs.groupby(["sub", "volatility"], as_index=False).agg(value=(col, "mean")).dropna()
        panels.append((label, wide_diff(cell, "value"), +1))

    common = sorted(set.intersection(*(set(d.index) for _, d, _ in panels)))
    raw = pd.DataFrame({label: d.reindex(common) for label, d, _ in panels})
    signs = pd.Series({label: sign for label, _, sign in panels})
    oriented = raw.mul(signs, axis=1)

    # The only scaling that reproduces a non-zero mean after "standardisation
    # across participants" is division by each contrast SD without mean-centering.
    scaled_uncentered = oriented / oriented.std(axis=0, ddof=1)
    composite = scaled_uncentered.sum(axis=1)
    eye_composite = scaled_uncentered[[
        "Target latency (ms)", "Total fixations", "Final-target dwell (ms)"
    ]].sum(axis=1)

    # A conventional z-score centers each measure across participants and therefore
    # forces the composite mean to zero. Report this to make the wording ambiguity explicit.
    z_centered = (oriented - oriented.mean(axis=0)) / oriented.std(axis=0, ddof=1)
    centered_composite = z_centered.sum(axis=1)

    h_t2, h_f, h_df1, h_df2, h_p = hotelling_t2(raw.to_numpy())

    eye_all = load_eye(capped=False)
    present = eye_all[
        eye_all["dist_present"].astype(str).str.lower().eq("present")
        & eye_all["first_fix"].notna()
    ].copy()
    cap = present.groupby(["sub", "volatility"], as_index=False).agg(
        value=("first_fix", lambda s: (s == "Dist").mean())
    )
    cap_diff = wide_diff(cap, "value")
    cap_summary = summarize(cap_diff)

    # Recheck the response letter's claimed anti-inertia interaction bound on the
    # recovered eye table for the manuscript's declared primary five-measure family.
    raw_eye = pd.read_csv(DERIVED / "eyetracking_all_recovered.csv")
    raw_eye["sub"] = raw_eye["sub"].astype(str).str.replace(r"\D", "", regex=True)
    raw_eye = raw_eye[
        ~raw_eye["sub"].isin(EXCLUDED)
        & (raw_eye["outlier"] == 0)
        & (raw_eye["dist_rep"] <= 3)
        & raw_eye["dist_present"].astype(str).str.lower().eq("absent")
    ].copy()
    raw_eye["volatility"] = raw_eye["volatility"].astype(str).str.lower()
    raw_eye["abs_rep"] = raw_eye["ndist_rep"].clip(upper=3).astype(int)
    raw_eye["error_rate"] = 1 - raw_eye["correct"]
    raw_eye.loc[raw_eye["first_fix_latency"] < 0, "first_fix_latency"] = np.nan
    inertia = []
    for label, col in [
        ("RT", "rt"),
        ("Error rate", "error_rate"),
        ("Target latency", "tar_latency"),
        ("Total fixations", "snfix"),
        ("Final-target dwell", "final_target_dwell_time"),
    ]:
        d = raw_eye if col == "error_rate" else raw_eye[raw_eye["correct"] == 1]
        cells = d.dropna(subset=[col]).groupby(
            ["sub", "volatility", "abs_rep"], as_index=False
        ).agg(value=(col, "mean"))
        counts = cells.groupby("sub").size()
        cells = cells[cells["sub"].isin(counts[counts == counts.max()].index)]
        table = AnovaRM(cells, depvar="value", subject="sub", within=["volatility", "abs_rep"]).fit().anova_table
        row = table.loc["volatility:abs_rep"]
        inertia.append((label, float(row["F Value"]), float(row["Pr > F"])))

    lines = [
        "# Revision review numerical QC (2026-07-21)",
        "",
        "Current data sources: `behavior_all.csv` and recovered `eyetracking_all_recovered.csv`; subjects 7, 14, and 17 excluded; preprocessing mirrors `make_results_figures.py`.",
        "",
        "## Five distractor-absent measures",
        "",
        "| Measure | n | high − low | dz | t | p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, diff, _ in panels:
        s = summarize(diff)
        lines.append(
            f"| {label} | {s['n']} | {s['mean']:+.4f} | {s['dz']:+.3f} | {s['t']:+.3f} | {s['p']:.4f} |"
        )

    comp = summarize(composite)
    eye_comp = summarize(eye_composite)
    centered = summarize(centered_composite)
    lines += [
        "",
        "## Joint tests and directional composite",
        "",
        f"- Hotelling T² = {h_t2:.3f}, F({h_df1}, {h_df2}) = {h_f:.3f}, p = {h_p:.4f}.",
        f"- Sign-oriented, SD-scaled but **not mean-centered** five-measure sum: t({comp['n'] - 1}) = {comp['t']:.3f}, p = {comp['p']:.4f}.",
        f"- Analogous three-eye-measure sum: t({eye_comp['n'] - 1}) = {eye_comp['t']:.3f}, p = {eye_comp['p']:.4f}.",
        f"- Conventional mean-centered z-score sum: mean = {centered['mean']:+.6f}, t = {centered['t']:+.3f}, p = {centered['p']:.4f}.",
        "- Interpretation: the manuscript's reported t = 3.01 and eye-only t = 2.31 are reproducible only if 'standardised' means division by each contrast SD without mean-centering. The Methods should state that formula explicitly and should not call the contrast pre-specified unless there is a dated pre-analysis record.",
        "",
        "## All-run-position pooled oculomotor capture",
        "",
        f"- n = {cap_summary['n']}; high − low = {100 * cap_summary['mean']:+.2f} pp; t({cap_summary['n'] - 1}) = {cap_summary['t']:+.3f}; p = {cap_summary['p']:.4f}; dz = {cap_summary['dz']:+.3f}.",
        "",
        "## Recovered-data absent-run-position interactions",
        "",
        "This recomputes the declared primary five-measure family on the recovered eye table (RT, error rate, target latency, total fixations, final-target dwell).",
        "",
        "| Measure | Volatility × run-position F | p |",
        "|---|---:|---:|",
    ]
    for label, f_value, p_value in inertia:
        lines.append(f"| {label} | {f_value:.3f} | {p_value:.4f} |")
    lines += [
        "",
        f"Minimum interaction p = {min(p for _, _, p in inertia):.4f}.",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(OUT)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
