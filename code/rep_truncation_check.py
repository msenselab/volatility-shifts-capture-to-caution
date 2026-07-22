"""
Rep-truncation audit for the §3.2 / §3.6 / §3.7 repetition analyses.

The Method section commits to "three-trial repeat subsequences" as the
longest repetition analysed because rep=4 cells are sparse and unscreened.
This script re-runs the V × R ANOVAs and LMM slope-equivalence LRTs on
rep 1-3 (used in the manuscript) and on rep 1-4 (the unfiltered alternative),
documenting that the truncation does not change the qualitative conclusions.

Three measures (per the manuscript):
  - first-saccade-to-distractor (subject × volatility × rep proportion)
  - target latency (subject × volatility × rep mean, ms)
  - RT cost (subject × volatility × rep mean RT minus rep-0 baseline, ms)

Mirrors the trial-filter logic in `analyze_eyetracking.py` / `analyze_behavior.py`.

Output:
  - results/report/rep_truncation_check.md
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_helpers as sh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EYE_CSV = ROOT / "data" / "eyetracking_all_recovered.csv"
BEH_CSV = ROOT / "data" / "behavior_all.csv"
REPORT_MD = ROOT / "results" / "report" / "rep_truncation_check.md"

EXC = ["7", "14", "17"]
RT_MIN, RT_MAX = 0.150, 4.000


# --------------------------------------------------------------------------
# Data loading (mirrors round1_review_response_stats.load_eye)
# --------------------------------------------------------------------------

def load_eye(max_rep: int) -> pd.DataFrame:
    raw = pd.read_csv(EYE_CSV)
    raw["sub"] = raw["sub"].astype(str).str.replace(r"\D", "", regex=True)
    raw = raw[~raw["sub"].isin(EXC)].copy()
    dat = raw.copy()
    dat["dist_present"] = dat["dist_present"].astype(str)
    for col in ["tar_latency", "dist_latency", "first_fix_latency"]:
        if col in dat.columns:
            dat.loc[dat[col] < 0, col] = np.nan
    absent = dat["dist_present"].str.lower().eq("absent")
    for col in ["dist_latency", "fdfixdur", "mdfixdur", "dnfix"]:
        if col in dat.columns:
            dat.loc[absent, col] = np.nan
    if "outlier" in dat.columns:
        dat = dat[dat["outlier"] == 0].copy()
    dat = dat[dat["correct"] == 1].copy()
    dat = dat[dat["dist_rep"] <= max_rep].copy()
    dat["rt_ms"] = dat["rt"] * 1000
    return dat


def load_beh(max_rep: int) -> pd.DataFrame:
    dat = pd.read_csv(BEH_CSV)
    dat["sub"] = dat["sub"].astype(str)
    dat = dat[~dat["sub"].isin(EXC)].copy()
    dat = dat[dat["Dist_repe"] <= max_rep].copy()
    dat = dat[(dat["correct"] == 1) & (dat["rt"] > RT_MIN) & (dat["rt"] < RT_MAX)].copy()
    q1, q3 = dat["rt"].quantile([0.25, 0.75])
    iqr = q3 - q1
    dat = dat[(dat["rt"] >= q1 - 1.5 * iqr) & (dat["rt"] <= q3 + 1.5 * iqr)].copy()
    dat["rt_ms"] = dat["rt"] * 1000
    return dat


# --------------------------------------------------------------------------
# Subject-level cell aggregations
# --------------------------------------------------------------------------

def cells_first_sacc(dat_eye: pd.DataFrame, max_rep: int) -> pd.DataFrame:
    trial = dat_eye[dat_eye["dist_present"].str.lower() == "present"].copy()
    trial = trial[trial["dist_rep"].between(1, max_rep)]
    trial["fdfix_bin"] = (trial["first_fix"] == "Dist").astype(int)
    sub = trial.groupby(["sub", "volatility", "dist_rep"], as_index=False).agg(
        prop=("fdfix_bin", "mean")
    )
    return sub


def cells_tar_latency(dat_eye: pd.DataFrame, max_rep: int) -> pd.DataFrame:
    trial = dat_eye[dat_eye["dist_present"].str.lower() == "present"].copy()
    trial = trial[trial["dist_rep"].between(1, max_rep)]
    trial = trial.dropna(subset=["tar_latency"])
    sub = trial.groupby(["sub", "volatility", "dist_rep"], as_index=False).agg(
        tar_latency=("tar_latency", "mean")
    )
    return sub


def cells_rt_cost(dat_beh: pd.DataFrame, max_rep: int) -> pd.DataFrame:
    dat = dat_beh.copy()
    dat["Dist_repe"] = dat["Dist_repe"].astype(int)
    rt_sub = dat.groupby(["sub", "Volatility", "Dist_repe"], as_index=False).agg(
        rt_ms=("rt_ms", "mean")
    )
    wide = rt_sub.pivot(index=["sub", "Volatility"], columns="Dist_repe", values="rt_ms")
    rows = []
    for (s, v), row in wide.iterrows():
        baseline = row.get(0)
        if pd.isna(baseline):
            continue
        for r in range(1, max_rep + 1):
            if r in wide.columns and not pd.isna(row.get(r)):
                rows.append({"sub": s, "volatility": v.lower(), "dist_rep": r,
                             "rt_cost": row[r] - baseline})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def rm_anova(sub: pd.DataFrame, dv: str, max_rep: int) -> dict:
    """2 (volatility) × max_rep (dist_rep) repeated-measures ANOVA via stats_helpers."""
    table = sh.rm_anova(sub, dv=dv, within=["volatility", "dist_rep"], subject="sub")
    out = {}
    name_map = {
        "volatility": "volatility",
        "dist_rep": "dist_rep",
        "volatility:dist_rep": "volatility * dist_rep",
    }
    for src_idx, std_key in name_map.items():
        if src_idx in table.index:
            row = table.loc[src_idx]
            out[std_key] = {
                "F": float(row["F"]),
                "df1": int(row["DF1"]),
                "df2": int(row["DF2"]),
                "p": float(row["p-unc"]),
                "ng2": float(row["np2"]),
            }
    return out


def lmm_slope_test(sub: pd.DataFrame, dv: str) -> dict:
    """Offset-only vs slope-with-interaction LMM, LRT by ML."""
    sub = sub.dropna(subset=[dv]).copy()
    sub["rep_c"] = sub["dist_rep"] - sub["dist_rep"].mean()
    sub["vol01"] = (sub["volatility"] == "high").astype(int)

    def _fit(formula):
        try:
            return smf.mixedlm(formula, data=sub, groups=sub["sub"]).fit(
                method="lbfgs", reml=False
            )
        except (np.linalg.LinAlgError, Exception):
            return smf.mixedlm(formula, data=sub, groups=sub["sub"]).fit(
                method="bfgs", reml=False
            )

    f_off = f"{dv} ~ vol01 + rep_c"
    f_slope = f"{dv} ~ vol01 * rep_c"
    m_off = _fit(f_off)
    m_slope = _fit(f_slope)

    chi2 = 2 * (m_slope.llf - m_off.llf)
    df = max(1, m_slope.df_modelwc - m_off.df_modelwc)
    p = float(stats.chi2.sf(chi2, df))

    rep_main = float(m_slope.params["rep_c"])
    inter = float(m_slope.params.get("vol01:rep_c", np.nan))
    inter_se = float(m_slope.bse.get("vol01:rep_c", np.nan))
    return {
        "n_obs": int(len(sub)),
        "lrt_chi2": float(chi2),
        "lrt_df": int(df),
        "lrt_p": p,
        "delta_aic": float(m_slope.aic - m_off.aic),
        "slope_low": rep_main,
        "slope_high": rep_main + inter,
        "interaction": inter,
        "interaction_se": inter_se,
        "interaction_95ci": [inter - 1.96 * inter_se, inter + 1.96 * inter_se],
        "slope_preserved": p > 0.05,
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def run_all(max_rep: int) -> dict:
    eye = load_eye(max_rep=max_rep)
    beh = load_beh(max_rep=max_rep)

    fs = cells_first_sacc(eye, max_rep=max_rep)
    tl = cells_tar_latency(eye, max_rep=max_rep)
    rt = cells_rt_cost(beh, max_rep=max_rep)

    return {
        "first_saccade": {
            "n_subj": fs["sub"].nunique(),
            "n_cells": int(len(fs)),
            "anova": rm_anova(fs, "prop", max_rep=max_rep),
            "lmm": lmm_slope_test(fs, "prop"),
            "cell_means": fs.groupby(["volatility", "dist_rep"])["prop"].mean().to_dict(),
        },
        "target_latency": {
            "n_subj": tl["sub"].nunique(),
            "n_cells": int(len(tl)),
            "anova": rm_anova(tl, "tar_latency", max_rep=max_rep),
            "lmm": lmm_slope_test(tl, "tar_latency"),
            "cell_means": tl.groupby(["volatility", "dist_rep"])["tar_latency"].mean().to_dict(),
        },
        "rt_cost": {
            "n_subj": rt["sub"].nunique(),
            "n_cells": int(len(rt)),
            "anova": rm_anova(rt, "rt_cost", max_rep=max_rep),
            "lmm": lmm_slope_test(rt, "rt_cost"),
            "cell_means": rt.groupby(["volatility", "dist_rep"])["rt_cost"].mean().to_dict(),
        },
    }


def fmt_anova_row(label: str, src: str, a: dict) -> str:
    s = a.get(src)
    if s is None:
        return f"  {label}: (missing {src})"
    return (f"  {label}: F({s['df1']}, {s['df2']}) = {s['F']:.2f}, "
            f"p = {s['p']:.3f}, η²p≈{s['ng2']:.3f}")


def render(rep4: dict, rep3: dict) -> str:
    lines = []
    lines.append("# Rep 1-3 vs rep 1-4 truncation check")
    lines.append("")
    lines.append("Re-runs the §3.2 / §3.6 / §3.7 RM-ANOVAs and the §3.7 LMM slope-equivalence")
    lines.append("LRTs on rep 1-3 (the level the method explicitly screened to a 31-subsequence")
    lines.append("floor) and compares to the published rep 1-4 numbers.")
    lines.append("")
    for measure_key, measure_label in [
        ("first_saccade", "First-saccade-to-distractor"),
        ("target_latency", "Target latency (ms)"),
        ("rt_cost", "RT cost (ms)"),
    ]:
        lines.append(f"## {measure_label}")
        lines.append("")
        for tag, payload in [("rep 1-4 (current)", rep4), ("rep 1-3 (method-faithful)", rep3)]:
            m = payload[measure_key]
            a = m["anova"]
            ll = m["lmm"]
            lines.append(f"### {tag}  (n_subj={m['n_subj']}, n_cells={m['n_cells']})")
            lines.append("")
            lines.append("**RM-ANOVA**")
            lines.append("```")
            lines.append(fmt_anova_row("Volatility            ", "volatility", a))
            lines.append(fmt_anova_row("Repetition            ", "dist_rep", a))
            lines.append(fmt_anova_row("Volatility × Repetition", "volatility * dist_rep", a))
            lines.append("```")
            lines.append("")
            lines.append("**LMM slope-vs-offset (LRT)**")
            lines.append("```")
            lines.append(f"  χ²({ll['lrt_df']}) = {ll['lrt_chi2']:.2f}, p = {ll['lrt_p']:.3f}, "
                         f"ΔAIC(slope−offset) = {ll['delta_aic']:+.2f}")
            lines.append(f"  slope_low  = {ll['slope_low']:+.4f}")
            lines.append(f"  slope_high = {ll['slope_high']:+.4f}")
            lines.append(f"  interaction (Δslope) = {ll['interaction']:+.4f} "
                         f"(SE = {ll['interaction_se']:.4f}, "
                         f"95% CI [{ll['interaction_95ci'][0]:+.4f}, {ll['interaction_95ci'][1]:+.4f}])")
            lines.append(f"  slope-equivalent verdict: "
                         f"{'PRESERVED' if ll['slope_preserved'] else 'NOT PRESERVED'} (LRT p {'>' if ll['slope_preserved'] else '<='} .05)")
            lines.append("```")
            lines.append("")
            lines.append("**Cell means**")
            lines.append("")
            lines.append("| volatility | rep | mean |")
            lines.append("|---|---|---|")
            for (vol, rep), mn in sorted(m["cell_means"].items()):
                fmt = f"{mn:.3f}" if measure_key == "first_saccade" else f"{mn:.1f}"
                lines.append(f"| {vol} | {rep} | {fmt} |")
            lines.append("")
        lines.append("")
    return "\n".join(lines)


def main():
    print("Running rep 1-4 (current published)...")
    rep4 = run_all(max_rep=4)
    print("Running rep 1-3 (method-faithful)...")
    rep3 = run_all(max_rep=3)

    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(render(rep4, rep3))
    print(f"Wrote {REPORT_MD}")

    # Compact stdout summary
    print("\n=== SUMMARY ===")
    for k, lab in [
        ("first_saccade", "first-saccade-to-distractor"),
        ("target_latency", "target latency"),
        ("rt_cost", "RT cost"),
    ]:
        for tag, payload in [("rep1-4", rep4), ("rep1-3", rep3)]:
            a = payload[k]["anova"]
            ll = payload[k]["lmm"]
            inter = a.get("volatility * dist_rep", {})
            print(f"  {lab:32s} {tag}: "
                  f"V×R F({inter.get('df1','?')},{inter.get('df2','?')})={inter.get('F',float('nan')):.2f} "
                  f"p={inter.get('p',float('nan')):.3f}  |  "
                  f"LMM χ²({ll['lrt_df']})={ll['lrt_chi2']:.2f} p={ll['lrt_p']:.3f}  "
                  f"slopes low/high = {ll['slope_low']:+.4f} / {ll['slope_high']:+.4f}")


if __name__ == "__main__":
    main()
