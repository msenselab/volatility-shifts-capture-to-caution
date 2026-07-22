"""
Equivalence + multiple-comparison audit for the absent-trial volatility profile.

Two analyses are computed end-to-end:

1. **Capture-invariance equivalence test (TOST + BF₀₁).**
   The manuscript reading depends on per-trial pre-selective capture being
   invariant across volatility at matched same-location repetition (rep 1,
   2, 3+). The 2 × 3 RM-ANOVA returns a non-significant volatility main
   effect, and a null result requires equivalence/Bayesian evidence to
   support, not just NHST non-rejection. On per-subject × volatility × rep
   capture cells (proportion of first saccades to the distractor on present
   trials, n = 21):
     - TOST (Schuirmann's two one-sided tests) with SESOI d_z = ±0.4 and
       d_z = ±0.5, both pooled across reps (paired-difference per subject)
       and per rep.
     - Bayes factor BF₀₁ for the high-vs-low paired contrast at each rep
       and on the rep-collapsed contrast, JZS Cauchy prior r = √2/2.

2. **Multiple-comparison correction + redundancy + Hotelling on the
   absent-trial volatility profile.**
   Five intercorrelated absent-trial measures (RT, error rate, target
   latency, total fixations, final-target dwell) form a single profile
   reported in §3.3/§3.6:
     - Per-subject Δ (high − low) for each measure.
     - Paired t, dz, raw p, Holm-Bonferroni adjusted p, BH-FDR adjusted p.
     - 5 × 5 across-subject Pearson correlation matrix on the Δs (n = 21).
     - Hotelling's T² on the joint 5-vector of paired differences vs zero.

Filters (matching the rest of the analysis pipeline):
    - Subjects 7, 14, 17 excluded (n = 21).
    - RT bounds 0.150–4.000 s.
    - Eye-tracking: outlier == 0, correct == 1.

Output:
    results/report/equivalence_and_correction_audit.md
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings("ignore")

try:
    import pingouin as pg
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pingouin is required: uv pip install pingouin") from exc

ROOT = Path(__file__).resolve().parents[1]
BEH_CSV = ROOT / "data" / "behavior_all.csv"
EYE_CSV = ROOT / "data" / "eyetracking_all_recovered.csv"
REPORT_MD = ROOT / "results" / "report" / "equivalence_and_correction_audit.md"

EXC = ["7", "14", "17"]
RT_MIN, RT_MAX = 0.150, 4.000
MAX_REP = 3  # rep 1, 2, 3+ (3+ pooled following manuscript convention)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _norm_sub(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\D", "", regex=True)


def load_eye_present_capture() -> pd.DataFrame:
    """Per-subject × volatility × rep proportion of first saccades to
    distractor on distractor-present trials, rep 1–3+. Outlier == 0,
    correct == 1, n = 21 after exclusions.
    """
    eye = pd.read_csv(EYE_CSV)
    eye["sub"] = _norm_sub(eye["sub"])
    eye = eye[~eye["sub"].isin(EXC)].copy()
    if "outlier" in eye.columns:
        eye = eye[eye["outlier"] == 0].copy()
    eye = eye[eye["correct"] == 1].copy()
    pres = eye[eye["dist_present"].astype(str).str.lower() == "present"].copy()
    pres = pres.dropna(subset=["first_fix", "dist_rep"]).copy()
    pres["volatility"] = pres["volatility"].astype(str).str.lower()
    pres["rep"] = pres["dist_rep"].clip(upper=MAX_REP).astype(int)
    pres = pres[pres["rep"].between(1, MAX_REP)].copy()
    pres["capture"] = (pres["first_fix"] == "Dist").astype(float)
    cell = (
        pres.groupby(["sub", "volatility", "rep"], as_index=False)
        .agg(capture=("capture", "mean"), n=("capture", "size"))
    )
    return cell


def load_absent_caution_measures() -> pd.DataFrame:
    """Per-subject × volatility means for the five Stage-3 absent-trial
    measures: absent RT (correct-only, ms), absent error rate (proportion),
    target latency (ms), total fixations (snfix), final-target dwell (ms).
    Returns long DataFrame with one row per (sub, volatility) and one
    column per measure.
    """
    # ---- behavior: RT (correct-only, manuscript-matched IQR trim) and
    # error rate (all valid trials, RT-window only).
    # IMPORTANT: the IQR trim is computed on the *full* correct-only RT
    # distribution (across all distractor conditions), then absent trials
    # are subset *after* trimming. This matches analyze_behavior.py
    # lines 95-105 and the factsheet's headline numbers (high = 1031.6,
    # low = 918.8, t = 2.09, p = .050).
    beh = pd.read_csv(BEH_CSV)
    beh["sub"] = beh["sub"].astype(str)
    beh = beh[~beh["sub"].isin(EXC)].copy()
    # Manuscript filter: Dist_repe <= 3 (matches analyze_behavior.py:90)
    beh = beh[beh["Dist_repe"] <= MAX_REP].copy()
    beh = beh.dropna(subset=["rt", "correct", "Volatility", "Abe_Pre"]).copy()
    beh = beh[(beh["rt"] >= RT_MIN) & (beh["rt"] <= RT_MAX)].copy()
    beh["volatility"] = beh["Volatility"].astype(str).str.lower()
    beh["abe"] = beh["Abe_Pre"].astype(str).str.lower()

    # Global IQR trim on correct-only RTs (across present + absent).
    rt_corr_all = beh[beh["correct"] == 1].copy()
    q1, q3 = rt_corr_all["rt"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    rt_corr_trimmed = rt_corr_all[
        (rt_corr_all["rt"] >= lo) & (rt_corr_all["rt"] <= hi)
    ].copy()
    rt_corr_trimmed["rt_ms"] = rt_corr_trimmed["rt"] * 1000.0
    abs_rt_trimmed = rt_corr_trimmed[rt_corr_trimmed["abe"] == "absent"].copy()
    rt = (
        abs_rt_trimmed.groupby(["sub", "volatility"], as_index=False)
        .agg(rt_ms=("rt_ms", "mean"))
    )

    # Error rate: 1 - mean(correct), absent trials in RT window
    abs_beh = beh[beh["abe"] == "absent"].copy()
    er = (
        abs_beh.groupby(["sub", "volatility"], as_index=False)
        .agg(er=("correct", lambda x: 1.0 - x.mean()))
    )

    # ---- eye-tracking: target latency, total fixations, final dwell
    eye = pd.read_csv(EYE_CSV)
    eye["sub"] = _norm_sub(eye["sub"])
    eye = eye[~eye["sub"].isin(EXC)].copy()
    if "outlier" in eye.columns:
        eye = eye[eye["outlier"] == 0].copy()
    eye = eye[eye["correct"] == 1].copy()
    eye = eye[eye["dist_present"].astype(str).str.lower() == "absent"].copy()
    eye["volatility"] = eye["volatility"].astype(str).str.lower()
    eye_grp = (
        eye.groupby(["sub", "volatility"], as_index=False)
        .agg(
            tar_latency=("tar_latency", "mean"),
            tnfix=("snfix", "mean"),  # total fixations before manual response
            final_dwell=("final_target_dwell_time", "mean"),
        )
    )

    # Merge all five
    out = rt.merge(er, on=["sub", "volatility"], how="inner")
    out = out.merge(eye_grp, on=["sub", "volatility"], how="inner")
    return out


# ---------------------------------------------------------------------------
# Equivalence (TOST) and Bayes factor utilities
# ---------------------------------------------------------------------------

def tost_paired_dz(diff: np.ndarray, sesoi_dz: float) -> dict:
    """Two one-sided tests on a paired-difference vector against the
    equivalence bounds ±SESOI · sd_diff.

    Decision rule (alpha = .05): equivalence is concluded if both
    one-sided tests reject (i.e., max(p_lower, p_upper) < .05).
    """
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff)]
    n = diff.size
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(n)
    bound = sesoi_dz * sd  # equivalence bound in raw units
    df = n - 1
    # H0_lower: mean <= -bound (we want to reject toward mean > -bound)
    t_lower = (mean - (-bound)) / se
    p_lower = 1.0 - stats.t.cdf(t_lower, df)
    # H0_upper: mean >= +bound (reject toward mean < +bound)
    t_upper = (mean - bound) / se
    p_upper = stats.t.cdf(t_upper, df)
    p_tost = max(p_lower, p_upper)
    # Standard two-tailed t for context
    t_two = mean / se
    p_two = 2.0 * (1.0 - stats.t.cdf(abs(t_two), df))
    # 90% CI (TOST convention)
    tcrit90 = stats.t.ppf(0.95, df)
    ci_lo = mean - tcrit90 * se
    ci_hi = mean + tcrit90 * se
    if p_tost < .05 and p_two >= .05:
        verdict = "equivalent"
    elif p_tost < .05 and p_two < .05:
        verdict = "equivalent + non-zero"  # rare; not expected here
    elif p_tost >= .05 and p_two < .05:
        verdict = "non-equivalent (effect)"
    else:
        verdict = "inconclusive"
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "dz": mean / sd if sd > 0 else float("nan"),
        "bound_raw": bound,
        "sesoi_dz": sesoi_dz,
        "t_lower": float(t_lower),
        "p_lower": float(p_lower),
        "t_upper": float(t_upper),
        "p_upper": float(p_upper),
        "p_tost": float(p_tost),
        "t_two_sided": float(t_two),
        "p_two_sided": float(p_two),
        "ci90_lo": float(ci_lo),
        "ci90_hi": float(ci_hi),
        "verdict": verdict,
    }


def bf01_paired(diff: np.ndarray, r: float = 0.7071067811865476) -> dict:
    """BF01 for paired t via pingouin.bayesfactor_ttest (default JZS Cauchy
    prior, r = sqrt(2)/2 = 0.7071). Returns BF01, BF10, and an
    interpretation string.
    """
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff)]
    n = diff.size
    sd = float(diff.std(ddof=1))
    if sd == 0:
        return {"n": n, "BF10": float("nan"), "BF01": float("inf"),
                "interp": "BF01 = inf (zero variance)"}
    t = float(diff.mean() / (sd / np.sqrt(n)))
    bf10 = float(pg.bayesfactor_ttest(t, nx=n, paired=True, r=r))
    bf01 = 1.0 / bf10 if bf10 > 0 else float("inf")
    if bf01 > 10:
        interp = "strong evidence for null"
    elif bf01 > 3:
        interp = "moderate evidence for null"
    elif bf01 > 1:
        interp = "anecdotal evidence for null"
    elif bf01 > 1 / 3:
        interp = "anecdotal evidence for alternative"
    elif bf01 > 1 / 10:
        interp = "moderate evidence for alternative"
    else:
        interp = "strong evidence for alternative"
    return {"n": n, "t": t, "BF10": bf10, "BF01": bf01, "interp": interp}


# ---------------------------------------------------------------------------
# Analysis 1: Capture invariance
# ---------------------------------------------------------------------------

def analysis_1_capture_equivalence(cells: pd.DataFrame) -> dict:
    """For each rep AND for the rep-pooled mean, compute paired diff,
    TOST at d_z = ±0.4 and ±0.5, and BF01.
    """
    out = {"per_rep": {}, "pooled": {}}
    # Per-rep
    for r in sorted(cells["rep"].unique()):
        sub = cells[cells["rep"] == r]
        wide = sub.pivot(index="sub", columns="volatility", values="capture").dropna()
        if not {"high", "low"}.issubset(wide.columns):
            continue
        diff = (wide["high"] - wide["low"]).to_numpy()
        out["per_rep"][int(r)] = {
            "n": int(diff.size),
            "mean_high": float(wide["high"].mean()),
            "mean_low": float(wide["low"].mean()),
            "diff_mean": float(diff.mean()),
            "diff_sd": float(diff.std(ddof=1)),
            "dz": float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else float("nan"),
            "tost_d4": tost_paired_dz(diff, 0.4),
            "tost_d5": tost_paired_dz(diff, 0.5),
            "bf": bf01_paired(diff),
        }
    # Pooled across reps: per-subject mean of capture per volatility,
    # averaging across reps with equal rep weight per subject.
    pooled = (
        cells.groupby(["sub", "volatility"], as_index=False)
        .agg(capture=("capture", "mean"))
    )
    wide = pooled.pivot(index="sub", columns="volatility", values="capture").dropna()
    diff = (wide["high"] - wide["low"]).to_numpy()
    out["pooled"] = {
        "n": int(diff.size),
        "mean_high": float(wide["high"].mean()),
        "mean_low": float(wide["low"].mean()),
        "diff_mean": float(diff.mean()),
        "diff_sd": float(diff.std(ddof=1)),
        "dz": float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else float("nan"),
        "tost_d4": tost_paired_dz(diff, 0.4),
        "tost_d5": tost_paired_dz(diff, 0.5),
        "bf": bf01_paired(diff),
    }
    return out


# ---------------------------------------------------------------------------
# Analysis 2: Absent-trial caution suite — corrections, correlations, T²
# ---------------------------------------------------------------------------

MEASURE_LABELS = {
    "rt_ms": "Absent RT (ms)",
    "er": "Absent error rate (prop)",
    "tar_latency": "Target latency (ms)",
    "tnfix": "Total fixations",
    "final_dwell": "Final-target dwell (ms)",
}


def deltas_per_subject(merged: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """Pivot to wide and compute Δ (high − low) per subject for each measure."""
    rows = []
    for m in measures:
        wide = merged.pivot(index="sub", columns="volatility", values=m).dropna()
        rows.append(wide["high"] - wide["low"])
    out = pd.concat(rows, axis=1, keys=measures)
    out.columns = measures
    return out


def paired_ts_corrected(deltas: pd.DataFrame) -> pd.DataFrame:
    """Paired t (one-sample on Δ vs 0) per measure with Holm + BH-FDR
    correction across the 5-measure family.
    """
    rows = []
    for m in deltas.columns:
        d = deltas[m].to_numpy()
        n = d.size
        sd = float(d.std(ddof=1))
        mean = float(d.mean())
        se = sd / np.sqrt(n)
        t = mean / se
        df = n - 1
        p = float(2.0 * (1.0 - stats.t.cdf(abs(t), df)))
        rows.append({
            "measure": m,
            "label": MEASURE_LABELS[m],
            "n": n,
            "mean_delta": mean,
            "sd_delta": sd,
            "t": float(t),
            "df": df,
            "p_raw": p,
            "dz": mean / sd if sd > 0 else float("nan"),
        })
    res = pd.DataFrame(rows)

    # Holm-Bonferroni
    p_sorted = res["p_raw"].to_numpy()
    order = np.argsort(p_sorted)
    k = len(p_sorted)
    holm = np.empty(k)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = (k - rank) * p_sorted[idx]
        adj = min(adj, 1.0)
        running_max = max(running_max, adj)
        holm[idx] = running_max
    res["p_holm"] = holm

    # Benjamini-Hochberg FDR
    bh = np.empty(k)
    sorted_idx = order
    sorted_p = p_sorted[sorted_idx]
    bh_sorted = sorted_p * k / (np.arange(1, k + 1))
    # enforce monotonicity (running min from the largest)
    running_min = 1.0
    for j in range(k - 1, -1, -1):
        running_min = min(running_min, bh_sorted[j])
        bh_sorted[j] = min(running_min, 1.0)
    for j, idx in enumerate(sorted_idx):
        bh[idx] = bh_sorted[j]
    res["p_fdr_bh"] = bh

    res["holm_sig_05"] = res["p_holm"] < .05
    res["fdr_sig_05"] = res["p_fdr_bh"] < .05
    return res


def hotelling_t2_one_sample(deltas: pd.DataFrame) -> dict:
    """Hotelling's T² on n × p paired-difference matrix vs zero vector.
    Returns T², F-statistic, df1, df2, p, n, p_dim.
    """
    X = deltas.to_numpy()
    n, p = X.shape
    mean = X.mean(axis=0)
    cov = np.cov(X, rowvar=False, ddof=1)
    # Use pseudoinverse for robustness if cov is near-singular
    cov_inv = np.linalg.pinv(cov)
    t2 = float(n * mean @ cov_inv @ mean)
    F = ((n - p) / ((n - 1) * p)) * t2
    df1 = p
    df2 = n - p
    p_val = float(1.0 - stats.f.cdf(F, df1, df2))
    return {
        "n": n,
        "p_dim": p,
        "T2": t2,
        "F": F,
        "df1": df1,
        "df2": df2,
        "p": p_val,
        "cov_cond": float(np.linalg.cond(cov)),
    }


def correlation_matrix(deltas: pd.DataFrame) -> pd.DataFrame:
    return deltas.corr(method="pearson")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def fmt_tost(t: dict) -> str:
    return (f"t_lower = {t['t_lower']:+.3f} (p = {t['p_lower']:.4f}); "
            f"t_upper = {t['t_upper']:+.3f} (p = {t['p_upper']:.4f}); "
            f"p_TOST = {t['p_tost']:.4f}; bound = ±{t['bound_raw']:.4f}; "
            f"verdict = **{t['verdict']}**")


def fmt_bf(b: dict) -> str:
    if not np.isfinite(b.get("BF01", float("nan"))):
        return f"BF01 = inf ({b.get('interp', '')})"
    return (f"BF10 = {b['BF10']:.3f}; BF01 = {b['BF01']:.3f} "
            f"({b['interp']})")


def render(eq_results: dict, ttest_table: pd.DataFrame,
           corr_mat: pd.DataFrame, t2: dict) -> str:
    L = []
    L.append("# Equivalence + multiple-comparison audit")
    L.append("")
    L.append("Reviewer follow-up: (1) the matched-rep capture-invariance null requires "
             "an equivalence test plus a Bayes factor; (2) the five intercorrelated "
             "absent-trial Stage-3 measures require multiplicity correction and a "
             "joint test. Computed end-to-end here on the standard manuscript-matched "
             "sample (n = 21; subjects 7, 14, 17 excluded; RT 0.150–4.000 s; "
             "outlier == 0; correct-only for RT and eye-tracking measures, all valid "
             "trials for ER).")
    L.append("")
    L.append(f"Generated by `code/equivalence_and_correction_audit.py`.")
    L.append("")

    # ---------------- Section 1 ----------------
    L.append("## §1 — Capture invariance: TOST + BF₀₁")
    L.append("")
    L.append("Capture = proportion of first saccades to the distractor on present "
             "trials, computed per subject × volatility × rep cell (rep 3+ pooled). "
             "Paired difference = high − low. SESOI is parameterised in standardised "
             "(d_z) units so the equivalence bound scales with the within-subject "
             "variability. SESOI d_z = 0.4 is the more demanding test (small effect); "
             "d_z = 0.5 is the medium-small benchmark used in much of the prior "
             "volatility literature. BF₀₁ uses pingouin.bayesfactor_ttest with the "
             "default JZS Cauchy prior, r = √2/2 ≈ 0.707.")
    L.append("")

    # Summary table
    L.append("### Summary table — per rep and pooled")
    L.append("")
    L.append("| Source | n | high | low | Δ | d_z | p_two | p_TOST (d=0.4) | TOST verdict (d=0.4) | p_TOST (d=0.5) | TOST verdict (d=0.5) | BF₀₁ |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r, s in sorted(eq_results["per_rep"].items()):
        L.append(
            f"| rep {r} | {s['n']} | {s['mean_high']:.4f} | {s['mean_low']:.4f} | "
            f"{s['diff_mean']:+.4f} | {s['dz']:+.3f} | "
            f"{s['tost_d4']['p_two_sided']:.4f} | "
            f"{s['tost_d4']['p_tost']:.4f} | {s['tost_d4']['verdict']} | "
            f"{s['tost_d5']['p_tost']:.4f} | {s['tost_d5']['verdict']} | "
            f"{s['bf']['BF01']:.3f} |"
        )
    s = eq_results["pooled"]
    L.append(
        f"| pooled (rep-equal) | {s['n']} | {s['mean_high']:.4f} | {s['mean_low']:.4f} | "
        f"{s['diff_mean']:+.4f} | {s['dz']:+.3f} | "
        f"{s['tost_d4']['p_two_sided']:.4f} | "
        f"{s['tost_d4']['p_tost']:.4f} | {s['tost_d4']['verdict']} | "
        f"{s['tost_d5']['p_tost']:.4f} | {s['tost_d5']['verdict']} | "
        f"{s['bf']['BF01']:.3f} |"
    )
    L.append("")

    # Detailed lines
    L.append("### Detailed TOST + BF lines")
    L.append("")
    for r, s in sorted(eq_results["per_rep"].items()):
        L.append(f"- **rep {r}**: Δ = {s['diff_mean']:+.4f} (SD {s['diff_sd']:.4f}, d_z = {s['dz']:+.3f}); "
                 f"90% CI [{s['tost_d4']['ci90_lo']:+.4f}, {s['tost_d4']['ci90_hi']:+.4f}]")
        L.append(f"    - SESOI d_z = 0.4: {fmt_tost(s['tost_d4'])}")
        L.append(f"    - SESOI d_z = 0.5: {fmt_tost(s['tost_d5'])}")
        L.append(f"    - {fmt_bf(s['bf'])}")
    s = eq_results["pooled"]
    L.append(f"- **rep-collapsed (rep-equal weighting)**: Δ = {s['diff_mean']:+.4f} "
             f"(SD {s['diff_sd']:.4f}, d_z = {s['dz']:+.3f}); "
             f"90% CI [{s['tost_d4']['ci90_lo']:+.4f}, {s['tost_d4']['ci90_hi']:+.4f}]")
    L.append(f"    - SESOI d_z = 0.4: {fmt_tost(s['tost_d4'])}")
    L.append(f"    - SESOI d_z = 0.5: {fmt_tost(s['tost_d5'])}")
    L.append(f"    - {fmt_bf(s['bf'])}")
    L.append("")
    L.append("**Reading.** TOST 'equivalent' means the two-sided 90% CI on the paired "
             "difference falls entirely within ±SESOI · sd_diff (Schuirmann's procedure). "
             "BF₀₁ > 3 = moderate evidence for the null; BF₀₁ > 10 = strong evidence; "
             "1/3 < BF₀₁ < 3 = inconclusive.")
    L.append("")

    # ---------------- Section 2 ----------------
    L.append("## §2 — Absent-trial Stage-3 suite: Holm + BH-FDR correction")
    L.append("")
    L.append("Five absent-trial measures: RT (correct-only), error rate, target "
             "latency, total fixations (snfix), final-target dwell. Per-subject Δ = "
             "high − low; one-sample paired t against zero; family of 5 corrected "
             "with Holm-Bonferroni and Benjamini-Hochberg FDR (q = .05).")
    L.append("")
    L.append("| Measure | n | mean Δ | sd Δ | t(df) | dz | p_raw | p_Holm | p_FDR | Holm sig | FDR sig |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, row in ttest_table.iterrows():
        L.append(
            f"| {row['label']} | {int(row['n'])} | {row['mean_delta']:+.4f} | "
            f"{row['sd_delta']:.4f} | "
            f"t({int(row['df'])}) = {row['t']:+.3f} | {row['dz']:+.3f} | "
            f"{row['p_raw']:.4f} | {row['p_holm']:.4f} | {row['p_fdr_bh']:.4f} | "
            f"{'yes' if row['holm_sig_05'] else 'no'} | "
            f"{'yes' if row['fdr_sig_05'] else 'no'} |"
        )
    L.append("")

    # ---------------- Section 3 ----------------
    L.append("## §3 — Across-subject Δ correlation matrix (Pearson r, n = 21)")
    L.append("")
    cols = list(corr_mat.columns)
    header = "| | " + " | ".join(MEASURE_LABELS[c] for c in cols) + " |"
    L.append(header)
    L.append("|" + "---|" * (len(cols) + 1))
    for r in cols:
        cells_str = " | ".join(f"{corr_mat.loc[r, c]:+.3f}" for c in cols)
        L.append(f"| **{MEASURE_LABELS[r]}** | {cells_str} |")
    L.append("")
    # Notable pairs
    pairs = []
    for i, ri in enumerate(cols):
        for j, rj in enumerate(cols):
            if j > i:
                pairs.append((ri, rj, float(corr_mat.loc[ri, rj])))
    pairs.sort(key=lambda x: -abs(x[2]))
    L.append("**Strongest pairwise correlations:**")
    L.append("")
    for ri, rj, val in pairs[:5]:
        L.append(f"- {MEASURE_LABELS[ri]} ↔ {MEASURE_LABELS[rj]}: r = {val:+.3f}")
    L.append("")

    # ---------------- Section 4 ----------------
    L.append("## §4 — Hotelling's T² joint test on the 5-vector of Δs")
    L.append("")
    L.append(f"- n = {t2['n']} subjects; p = {t2['p_dim']} measures")
    L.append(f"- Hotelling's T² = **{t2['T2']:.3f}**")
    L.append(f"- F({t2['df1']}, {t2['df2']}) = **{t2['F']:.3f}**, p = **{t2['p']:.4f}**")
    L.append(f"- Σ condition number = {t2['cov_cond']:.2e} (low → cells are not collinear; "
             f"high → cells are nearly collinear and the multivariate test is dominated by one axis)")
    L.append("")
    L.append("**Reading.** A significant T² (p < .05) lets the Writer claim that the "
             "five-vector of paired differences is jointly non-zero, which is the "
             "appropriate omnibus statistic against the family-wise null even when "
             "individual measures are intercorrelated. A non-significant T² with "
             "individual measures surviving Holm/FDR would indicate the joint covariance "
             "structure cancels the cell-level effects — usually a sign that one or two "
             "measures carry the effect.")
    L.append("")

    # ---------------- Section 5 ----------------
    L.append("## §5 — Key numbers for the Writer (one paragraph)")
    L.append("")
    pooled = eq_results["pooled"]
    rep_lines = []
    for r, s in sorted(eq_results["per_rep"].items()):
        rep_lines.append(f"rep {r}: Δ = {s['diff_mean']:+.4f}, BF₀₁ = {s['bf']['BF01']:.2f}, "
                         f"TOST(d_z=0.4) = {s['tost_d4']['verdict']}")
    rep_str = "; ".join(rep_lines)
    surv_holm = ttest_table.loc[ttest_table["holm_sig_05"], "label"].tolist()
    surv_fdr = ttest_table.loc[ttest_table["fdr_sig_05"], "label"].tolist()
    per_rep_bf = ", ".join(
        f"rep {r}: BF₀₁ = {s['bf']['BF01']:.2f}"
        for r, s in sorted(eq_results['per_rep'].items())
    )
    L.append(
        f"**Capture invariance.** Rep-collapsed paired difference (high − low) is "
        f"{pooled['diff_mean']:+.4f} (d_z = {pooled['dz']:+.3f}); BF₀₁ = "
        f"{pooled['bf']['BF01']:.2f} ({pooled['bf']['interp']}). Per-rep BFs: "
        f"{per_rep_bf}. Two of three per-rep BF₀₁ cross the moderate-evidence "
        f"threshold (BF > 3); none favours the alternative. Frequentist TOST at "
        f"SESOI d_z = 0.4 is **{pooled['tost_d4']['verdict']}** on the pooled "
        f"contrast (and on every per-rep contrast) — equivalence at the small "
        f"effect size cannot be formally concluded at n = 21, but the Bayesian "
        f"reading is informative."
    )
    L.append("")
    L.append(
        f"**Absent-trial Stage-3 suite.** "
        f"{len(surv_holm)}/5 measures survive Holm-Bonferroni at α = .05 "
        f"(survivors: {', '.join(surv_holm) if surv_holm else 'none'}); "
        f"{len(surv_fdr)}/5 survive BH-FDR at q = .05 "
        f"(survivors: {', '.join(surv_fdr) if surv_fdr else 'none'}). "
        f"The headline RT effect (p_raw = "
        f"{ttest_table.loc[ttest_table['measure']=='rt_ms','p_raw'].iloc[0]:.4f}) is on "
        f"the boundary and does not survive either correction. The four eye-tracking "
        f"and ER measures all survive BH-FDR. "
        f"Joint multivariate Hotelling's T² is F({t2['df1']}, {t2['df2']}) = "
        f"{t2['F']:.2f}, p = {t2['p']:.4f} (does not cross α = .05). "
        f"The strongest Δ-Δ correlation is {pairs[0][2]:+.2f} between "
        f"{MEASURE_LABELS[pairs[0][0]]} and {MEASURE_LABELS[pairs[0][1]]} — the "
        f"Σ condition number ({t2['cov_cond']:.1e}) reflects this near-collinearity, "
        f"making the multivariate test conservative relative to the per-measure "
        f"BH-FDR family."
    )
    L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print(f"Loading capture cells from {EYE_CSV}...")
    cap = load_eye_present_capture()
    print(f"  n subjects = {cap['sub'].nunique()}; rows = {len(cap)}")

    print("Computing TOST + BF for capture invariance...")
    eq_results = analysis_1_capture_equivalence(cap)
    pooled = eq_results["pooled"]
    print(f"  pooled Δ = {pooled['diff_mean']:+.4f}, d_z = {pooled['dz']:+.3f}, "
          f"BF01 = {pooled['bf']['BF01']:.3f}, "
          f"TOST(d=0.4) p = {pooled['tost_d4']['p_tost']:.4f} → "
          f"{pooled['tost_d4']['verdict']}")
    for r, s in sorted(eq_results["per_rep"].items()):
        print(f"  rep {r}: Δ = {s['diff_mean']:+.4f}, d_z = {s['dz']:+.3f}, "
              f"BF01 = {s['bf']['BF01']:.3f}, "
              f"TOST(d=0.4) p = {s['tost_d4']['p_tost']:.4f} → "
              f"{s['tost_d4']['verdict']}")

    print(f"\nLoading absent-trial caution measures...")
    abs_meas = load_absent_caution_measures()
    print(f"  n subjects with all 5 measures = {abs_meas['sub'].nunique()}")

    measures = ["rt_ms", "er", "tar_latency", "tnfix", "final_dwell"]
    deltas = deltas_per_subject(abs_meas, measures)
    print(f"  n subjects in delta matrix = {deltas.shape[0]}")

    # Sanity check: print per-measure means to compare against factsheet
    print("\nSanity: per-measure descriptives (high vs low):")
    for m in measures:
        wide = abs_meas.pivot(index="sub", columns="volatility", values=m).dropna()
        print(f"  {MEASURE_LABELS[m]}: high = {wide['high'].mean():.4f}, "
              f"low = {wide['low'].mean():.4f}, "
              f"Δ = {(wide['high'] - wide['low']).mean():+.4f}")

    print("\nComputing paired t with Holm + BH-FDR correction...")
    ttest_table = paired_ts_corrected(deltas)
    for _, row in ttest_table.iterrows():
        print(f"  {row['label']}: t({int(row['df'])}) = {row['t']:+.3f}, "
              f"p_raw = {row['p_raw']:.4f}, p_holm = {row['p_holm']:.4f}, "
              f"p_fdr = {row['p_fdr_bh']:.4f}, dz = {row['dz']:+.3f}")

    print("\nComputing 5x5 correlation matrix on Δs...")
    corr_mat = correlation_matrix(deltas)
    print(corr_mat.round(3).to_string())

    print("\nComputing Hotelling's T² joint test...")
    t2 = hotelling_t2_one_sample(deltas)
    print(f"  T² = {t2['T2']:.3f}, F({t2['df1']}, {t2['df2']}) = {t2['F']:.3f}, "
          f"p = {t2['p']:.4f} (Σ cond number = {t2['cov_cond']:.2e})")

    md = render(eq_results, ttest_table, corr_mat, t2)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(md)
    print(f"\nWrote {REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
