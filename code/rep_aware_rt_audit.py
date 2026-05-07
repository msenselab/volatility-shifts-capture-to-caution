"""
Repetition-aware RT audit for the §3.5 DDM rep-mixture interpretation.

Question: at matched same-location repetition (rep 1, 2, 3+), does
distractor-present RT still differ across high vs low volatility?

The HSSM fits (M0-M3) treat all distractor-present trials as a single cell
without a repetition regressor. With high-vol's Markov sequence putting
~70% of present trials at rep-1 (intrinsically slow) vs low-vol's 31%,
a static DDM may absorb the rep mixture into a spurious volatility-on-drift
contrast. This script tests the empirical premise: if RT_present is
invariant at matched rep, the DDM's Δv = -0.29 is necessarily rep-mixture
absorption.

We run the test under two filters:
  - HSSM-matched: same RT window (0.150-4.000 s), all trials (incl. errors),
    same excluded subjects. Speaks directly to the model.
  - Manuscript-matched: HSSM filter + correct-only + IQR trim. Speaks to
    the §3.1 behavioural table.

Output: results/report/rep_aware_rt_audit.md
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_helpers as sh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BEH_CSV = ROOT / "data" / "behavior_all.csv"
REPORT_MD = ROOT / "results" / "report" / "rep_aware_rt_audit.md"

EXC = ["7", "14", "17"]
RT_MIN, RT_MAX = 0.150, 4.000
MAX_REP = 3  # rep 1, 2, 3 (rep 3+ pooled following manuscript convention)


def load_hssm_filter() -> pd.DataFrame:
    """HSSM-matched filter: lines 75-97 of fit_hssm_ddm_three_level.py."""
    df = pd.read_csv(BEH_CSV)
    df["sub"] = df["sub"].astype(str)
    df = df[~df["sub"].isin(EXC)].copy()
    df = df[(df["rt"] >= RT_MIN) & (df["rt"] <= RT_MAX)].copy()
    df = df.dropna(subset=["rt", "correct", "Volatility", "Abe_Pre"]).copy()
    df["rt_ms"] = df["rt"] * 1000.0
    return df


def load_manuscript_filter() -> pd.DataFrame:
    """Manuscript-matched filter: HSSM + correct-only + IQR trim per
    rep_truncation_check.py:load_beh."""
    dat = pd.read_csv(BEH_CSV)
    dat["sub"] = dat["sub"].astype(str)
    dat = dat[~dat["sub"].isin(EXC)].copy()
    dat = dat[dat["Dist_repe"] <= MAX_REP].copy()
    dat = dat[(dat["correct"] == 1) & (dat["rt"] > RT_MIN) & (dat["rt"] < RT_MAX)].copy()
    q1, q3 = dat["rt"].quantile([0.25, 0.75])
    iqr = q3 - q1
    dat = dat[(dat["rt"] >= q1 - 1.5 * iqr) & (dat["rt"] <= q3 + 1.5 * iqr)].copy()
    dat["rt_ms"] = dat["rt"] * 1000.0
    return dat


def compute_present_rt_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Per (sub × volatility × rep) mean RT on distractor-present trials.
    Rep 3+ pooled. Returns long-format DataFrame with columns
    [sub, volatility, rep, rt_ms]."""
    pres = df[df["Abe_Pre"].astype(str).str.lower() == "present"].copy()
    pres["rep"] = pres["Dist_repe"].clip(upper=MAX_REP).astype(int)
    cell = pres.groupby(["sub", "Volatility", "rep"], as_index=False).agg(
        rt_ms=("rt_ms", "mean"),
        n=("rt_ms", "size"),
    )
    cell["volatility"] = cell["Volatility"].str.lower()
    return cell[["sub", "volatility", "rep", "rt_ms", "n"]]


def compute_absent_rt(df: pd.DataFrame) -> pd.DataFrame:
    """Per (sub × volatility) mean RT on distractor-absent trials."""
    abs_ = df[df["Abe_Pre"].astype(str).str.lower() == "absent"].copy()
    cell = abs_.groupby(["sub", "Volatility"], as_index=False).agg(
        rt_abs=("rt_ms", "mean"),
        n_abs=("rt_ms", "size"),
    )
    cell["volatility"] = cell["Volatility"].str.lower()
    return cell[["sub", "volatility", "rt_abs", "n_abs"]]


def per_rep_paired_t(cells: pd.DataFrame, dv: str = "rt_ms") -> dict:
    """For each rep, paired t (high vs low) on subject means.
    Drops subjects missing either cell."""
    out = {}
    for r in sorted(cells["rep"].unique()):
        sub = cells[cells["rep"] == r]
        wide = sub.pivot(index="sub", columns="volatility", values=dv).dropna()
        if not {"high", "low"}.issubset(wide.columns):
            continue
        diff = wide["high"] - wide["low"]
        t = stats.ttest_rel(wide["high"], wide["low"])
        out[int(r)] = {
            "n_subj": int(len(wide)),
            "mean_high": float(wide["high"].mean()),
            "mean_low": float(wide["low"].mean()),
            "diff_mean": float(diff.mean()),
            "diff_sd": float(diff.std(ddof=1)),
            "t": float(t.statistic),
            "df": int(len(wide) - 1),
            "p": float(t.pvalue),
            "dz": float(diff.mean() / diff.std(ddof=1)),
        }
    return out


def rm_anova_2x3(cells: pd.DataFrame, dv: str = "rt_ms") -> dict:
    """2 (volatility) × 3 (rep) RM-ANOVA on subject × cell means."""
    df = cells.dropna(subset=[dv]).copy()
    table = sh.rm_anova(df, dv=dv, within=["volatility", "rep"], subject="sub")
    out = {}
    for src_idx, std_key in [
        ("volatility", "volatility"),
        ("rep", "rep"),
        ("volatility:rep", "volatility * rep"),
    ]:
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


def per_rep_cost(present: pd.DataFrame, absent: pd.DataFrame) -> dict:
    """Sanity check: recover per-rep RT cost (present - absent) gaps."""
    merged = present.merge(absent, on=["sub", "volatility"], how="inner")
    merged["cost"] = merged["rt_ms"] - merged["rt_abs"]
    out = {}
    for r in sorted(merged["rep"].unique()):
        sub = merged[merged["rep"] == r]
        wide = sub.pivot(index="sub", columns="volatility", values="cost").dropna()
        if not {"high", "low"}.issubset(wide.columns):
            continue
        out[int(r)] = {
            "cost_high": float(wide["high"].mean()),
            "cost_low": float(wide["low"].mean()),
            "diff_mean": float((wide["high"] - wide["low"]).mean()),
        }
    return out


def trial_count_breakdown(cells: pd.DataFrame) -> dict:
    """Total present trials per (volatility, rep), summed across subjects."""
    out = {}
    for (vol, rep), sub in cells.groupby(["volatility", "rep"]):
        out[(vol, int(rep))] = int(sub["n"].sum())
    return out


def run_filter(df: pd.DataFrame, label: str) -> dict:
    present = compute_present_rt_cells(df)
    absent = compute_absent_rt(df)
    return {
        "label": label,
        "n_subj": present["sub"].nunique(),
        "trial_counts": trial_count_breakdown(present),
        "per_rep_t_present": per_rep_paired_t(present, "rt_ms"),
        "anova_present": rm_anova_2x3(present, "rt_ms"),
        "per_rep_cost": per_rep_cost(present, absent),
        "absent_means": {
            "high": float(absent.set_index(["sub", "volatility"]).xs("high", level="volatility")["rt_abs"].mean()),
            "low": float(absent.set_index(["sub", "volatility"]).xs("low", level="volatility")["rt_abs"].mean()),
        },
    }


def fmt_anova(label: str, src: str, a: dict) -> str:
    s = a.get(src)
    if s is None:
        return f"  {label}: (missing {src})"
    return (f"  {label}: F({s['df1']}, {s['df2']}) = {s['F']:.2f}, "
            f"p = {s['p']:.4f}, ηp² = {s['ng2']:.3f}")


def render(results: list[dict]) -> str:
    lines = []
    lines.append("# Within-rep RT audit: does volatility-on-RT survive matching on rep?")
    lines.append("")
    lines.append("**Question.** The HSSM models (M0–M3) include no repetition regressor on `v`. "
                 "With high-vol's Markov sequence putting ~70% of distractor-present trials at "
                 "rep-1 vs low-vol's 31%, the M1 drift contrast Δv = −0.29 on present trials "
                 "may be rep-mixture absorption rather than a per-trial volatility-on-drift "
                 "effect. This test asks the empirical premise directly: at matched rep, does "
                 "RT_present still differ across volatility?")
    lines.append("")
    lines.append("**Decision rule.**")
    lines.append("")
    lines.append("- **RT_present invariant at matched rep** (per-rep paired t all p > .05; "
                 "2×3 RM-ANOVA volatility main effect p > .05) → drift contrast is necessarily "
                 "rep-mixture absorption.")
    lines.append("- **RT_present differs at matched rep** → genuine per-trial volatility-on-RT "
                 "signal exists; warrants HSSM refit with `Dist_repe` regressor (Test 3).")
    lines.append("")

    for res in results:
        lines.append(f"## Filter: {res['label']}")
        lines.append("")
        lines.append(f"n subjects = {res['n_subj']}")
        lines.append("")

        lines.append("### Trial counts (present trials, summed across subjects)")
        lines.append("")
        lines.append("| volatility | rep 1 | rep 2 | rep 3+ |")
        lines.append("|---|---|---|---|")
        tc = res["trial_counts"]
        for vol in ("high", "low"):
            lines.append(f"| {vol} | "
                         f"{tc.get((vol, 1), 0)} | "
                         f"{tc.get((vol, 2), 0)} | "
                         f"{tc.get((vol, 3), 0)} |")
        lines.append("")

        lines.append("### Per-rep paired t on RT_present (high vs low)")
        lines.append("")
        lines.append("| rep | n | RT_high (ms) | RT_low (ms) | Δ (high − low) | t | df | p | dz |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in sorted(res["per_rep_t_present"].keys()):
            s = res["per_rep_t_present"][r]
            lines.append(f"| {r} | {s['n_subj']} | {s['mean_high']:.1f} | {s['mean_low']:.1f} | "
                         f"{s['diff_mean']:+.1f} | {s['t']:+.3f} | {s['df']} | {s['p']:.4f} | "
                         f"{s['dz']:+.3f} |")
        lines.append("")

        lines.append("### 2 (volatility) × 3 (rep) RM-ANOVA on RT_present")
        lines.append("")
        lines.append("```")
        a = res["anova_present"]
        lines.append(fmt_anova("Volatility            ", "volatility", a))
        lines.append(fmt_anova("Repetition            ", "rep", a))
        lines.append(fmt_anova("Volatility × Repetition", "volatility * rep", a))
        lines.append("```")
        lines.append("")

        lines.append("### Sanity check: per-rep RT cost (present − absent), expected ~+172/+220, +98/+130, +83/+106 high/low")
        lines.append("")
        lines.append("| rep | cost_high (ms) | cost_low (ms) | Δ (high − low) |")
        lines.append("|---|---|---|---|")
        for r in sorted(res["per_rep_cost"].keys()):
            c = res["per_rep_cost"][r]
            lines.append(f"| {r} | {c['cost_high']:.1f} | {c['cost_low']:.1f} | {c['diff_mean']:+.1f} |")
        lines.append("")

        lines.append("### Absent-trial baseline (rep-immune)")
        lines.append("")
        ab = res["absent_means"]
        lines.append(f"- absent high: {ab['high']:.1f} ms")
        lines.append(f"- absent low:  {ab['low']:.1f} ms")
        lines.append(f"- absent rise (high − low): {ab['high'] - ab['low']:+.1f} ms")
        lines.append("")

    lines.append("## Verdict synthesis")
    lines.append("")
    lines.append("Read the per-rep paired-t and the 2×3 RM-ANOVA volatility row in each table. "
                 "If both are null, the M1 drift contrast is rep-mixture artefact and the "
                 "manuscript's dual-mechanism story collapses to a single Stage-3 caution "
                 "mechanism. If RT_present differs reliably at matched rep, proceed to "
                 "Test 3 (HSSM refit with `Dist_repe` as a regressor on v).")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    print("Loading HSSM-matched data...")
    df_h = load_hssm_filter()
    print(f"  n trials = {len(df_h)}")
    print("Loading manuscript-matched data...")
    df_m = load_manuscript_filter()
    print(f"  n trials = {len(df_m)}")

    results = [
        run_filter(df_h, "HSSM-matched (RT 0.150-4.000 s, all trials including errors, no IQR trim)"),
        run_filter(df_m, "Manuscript-matched (HSSM filter + correct-only + IQR trim)"),
    ]

    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(render(results))
    print(f"Wrote {REPORT_MD}")

    print("\n=== STDOUT SUMMARY ===")
    for res in results:
        print(f"\n--- {res['label']} ---")
        a = res["anova_present"].get("volatility", {})
        print(f"2x3 RM-ANOVA volatility main effect on RT_present: "
              f"F({a.get('df1','?')},{a.get('df2','?')}) = {a.get('F', float('nan')):.2f}, "
              f"p = {a.get('p', float('nan')):.4f}, ηp² = {a.get('ng2', float('nan')):.3f}")
        print("Per-rep paired t (high vs low):")
        for r, s in sorted(res["per_rep_t_present"].items()):
            print(f"  rep {r}: t({s['df']}) = {s['t']:+.3f}, p = {s['p']:.4f}, "
                  f"dz = {s['dz']:+.3f}, Δ = {s['diff_mean']:+.1f} ms "
                  f"(n_high_trials = {res['trial_counts'].get(('high', r), 0)}, "
                  f"n_low_trials = {res['trial_counts'].get(('low', r), 0)})")


if __name__ == "__main__":
    main()
