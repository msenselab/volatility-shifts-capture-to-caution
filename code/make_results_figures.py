"""
Build the four publication figures for results.md.

Fig 2 — Trial-pooled signatures:
        (A) Mean RT in the trial-weighted 4-cell Volatility × Distractor design
            (the omnibus 2×2 ANOVA) — approximately additive, V×D interaction n.s.
        (B) Trial-pooled per-subject RT-defined distractor interference.
        (C) Trial-pooled first-saccade-to-distractor proportion on present trials.

Fig 3 — Distractor-absent volatility profile:
        five paired high/low volatility contrasts for RT, error rate,
        target latency, fixation count, and final-target dwell.

Fig 4 — Learning dynamics:
        (A) First-saccade-to-distractor × Repetition × Volatility
        (B) Target latency × Repetition × Volatility
        (C) RT cost × Repetition × Volatility

Fig 5 — Computational modelling:
        (A) Posterior densities for v_present_high vs v_present_low (M1)
        (B) Posterior densities for a_high vs a_low (M2)
        (C) LOO Δelpd bars: M3 vs {M1, M2, M0}
        (D) Reduced VKF RT model comparison: drift, boundary, and joint models

Output: data_release/figures/

Usage:
    uv run python code/make_results_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_config as pc

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data"
DDM_DIR = ROOT / "results" / "modeling_hssm_three_level_full"
VKF_DIR = ROOT / "results" / "modeling_vkf_reduced_va_subjectwise"
VKF_FAST_DIR = ROOT / "results" / "modeling_vkf_reduced_va_subjectwise_fast"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED_SUBS = ["7", "14", "17"]
RT_MIN, RT_MAX = 0.150, 4.000
MAX_DIST_REP = 3
VOL_ORDER = ["low", "high"]
VOL_LABEL = {"low": "Low volatility", "high": "High volatility"}

# Use the same colour map as the rest of the project.
COL_VOL = pc.COLORS_VOLATILITY


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_behavior() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load behavior_all.csv and apply the same RT/ER preprocessing as
    analyze_behavior.py (subject exclusion, RT bounds, IQR filter, dist_rep cap).
    """
    dat = pd.read_csv(DERIVED / "behavior_all.csv")
    dat["sub"] = dat["sub"].astype(str)
    dat = dat[~dat["sub"].isin(EXCLUDED_SUBS)].copy()
    dat = dat[dat["Dist_repe"] <= MAX_DIST_REP].copy()

    dat_er = dat[(dat["rt"] > RT_MIN) & (dat["rt"] < RT_MAX)].copy()
    dat_rt = dat_er[dat_er["correct"] == 1].copy()
    q1, q3 = dat_rt["rt"].quantile([0.25, 0.75])
    iqr = q3 - q1
    dat_rt = dat_rt[(dat_rt["rt"] >= q1 - 1.5 * iqr) & (dat_rt["rt"] <= q3 + 1.5 * iqr)].copy()

    dat_rt["rt_ms"] = dat_rt["rt"] * 1000
    dat_er["rt_ms"] = dat_er["rt"] * 1000
    return dat_rt, dat_er


def load_eye() -> pd.DataFrame:
    """Load eyetracking_all.csv and apply the same cleaning as analyze_eyetracking.py."""
    dat = pd.read_csv(DERIVED / "eyetracking_all.csv")
    dat["sub"] = dat["sub"].astype(str).str.replace(r"\D", "", regex=True)
    dat = dat[~dat["sub"].isin(EXCLUDED_SUBS)].copy()

    for col in ["tar_latency", "dist_latency", "first_fix_latency"]:
        if col in dat.columns:
            dat.loc[dat[col] < 0, col] = np.nan
    if "dist_present" in dat.columns:
        absent = dat["dist_present"].astype(str).str.lower().eq("absent")
        for col in ["dist_latency", "fdfixdur", "mdfixdur", "dnfix"]:
            if col in dat.columns:
                dat.loc[absent, col] = np.nan

    if "outlier" in dat.columns:
        dat = dat[dat["outlier"] == 0].copy()
    dat = dat[dat["correct"] == 1].copy()
    dat = dat[dat["dist_rep"] <= MAX_DIST_REP].copy()
    dat["rt_ms"] = dat["rt"] * 1000
    return dat


# ---------------------------------------------------------------------------
# Plotting primitives
# ---------------------------------------------------------------------------

def plot_paired_bars(ax, data, dv, *, ylabel, title=None, ylim=None,
                     show_lines=True, point_color=pc.COLOR_POINTS):
    """Two-bar volatility comparison with paired subject lines + SEM bars.

    When ``ylim`` is set, subject points outside the visible range are
    drawn at the corresponding axis edge as small triangle markers
    (▲ above, ▼ below) instead of being silently clipped. This keeps the
    bar height comfortably scaled while still signalling extreme subjects.
    """
    agg = data.groupby(["sub", "volatility"], as_index=False)[dv].mean()
    means = agg.groupby("volatility")[dv].mean().reindex(VOL_ORDER)
    sems = agg.groupby("volatility")[dv].sem().reindex(VOL_ORDER)

    xs = np.arange(len(VOL_ORDER))
    for i, vol in enumerate(VOL_ORDER):
        ax.bar(xs[i], means[vol], width=0.55, color=COL_VOL[vol],
               edgecolor="black", linewidth=0.5, alpha=0.85, zorder=1)
    ax.errorbar(xs, means.values, yerr=sems.values, fmt="none",
                ecolor="black", elinewidth=0.8, capthick=0.8, capsize=3, zorder=4)

    # Paired subject lines
    if show_lines:
        wide = agg.pivot(index="sub", columns="volatility", values=dv).reindex(columns=VOL_ORDER)
        jitter = (np.random.RandomState(0).rand(len(wide)) - 0.5) * 0.18
        ymin, ymax = ylim if ylim is not None else (-np.inf, np.inf)
        for j, (_, row) in enumerate(wide.iterrows()):
            vals = row.values.astype(float)
            x_jit = xs + jitter[j]
            ax.plot(x_jit, vals, color=point_color, alpha=0.35,
                    linewidth=0.5, zorder=2)
            in_range = (vals >= ymin) & (vals <= ymax)
            ax.scatter(x_jit[in_range], vals[in_range], s=10, color=point_color,
                       alpha=0.6, edgecolor="white", linewidth=0.3, zorder=3)
            above = vals > ymax
            below = vals < ymin
            if above.any():
                ax.scatter(x_jit[above], np.full(above.sum(), ymax),
                           marker="^", s=14, color=point_color, alpha=0.75,
                           edgecolor="white", linewidth=0.3, zorder=3,
                           clip_on=False)
            if below.any():
                ax.scatter(x_jit[below], np.full(below.sum(), ymin),
                           marker="v", s=14, color=point_color, alpha=0.75,
                           edgecolor="white", linewidth=0.3, zorder=3,
                           clip_on=False)

    ax.set_xticks(xs)
    ax.set_xticklabels([VOL_LABEL[v] for v in VOL_ORDER])
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(ylim)
    if title is not None:
        ax.set_title(title, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)


def plot_repetition_lines(ax, data, dv, *, ylabel, title=None,
                          x_levels=(1, 2, 3), x_label="Same-location run position"):
    """Two-line (volatility) plot across distractor-repetition levels with SEM bars."""
    sub_means = data.groupby(["sub", "volatility", "dist_rep"], as_index=False)[dv].mean()
    cell = sub_means.groupby(["volatility", "dist_rep"], as_index=False).agg(
        m=(dv, "mean"), s=(dv, "sem"))

    for vol in VOL_ORDER:
        sub = cell[cell["volatility"] == vol].set_index("dist_rep").reindex(x_levels)
        ax.errorbar(np.arange(len(x_levels)), sub["m"], yerr=sub["s"],
                    marker="o" if vol == "high" else "s",
                    color=COL_VOL[vol], linewidth=1.4, markersize=6,
                    markeredgecolor="white", markeredgewidth=0.6,
                    capsize=3, capthick=0.8, label=VOL_LABEL[vol])

    ax.set_xticks(np.arange(len(x_levels)))
    ax.set_xticklabels([str(x) for x in x_levels])
    ax.set_xlabel(x_label)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", frameon=False, fontsize=7)


# ---------------------------------------------------------------------------
# Figure 2 — The paradox
# ---------------------------------------------------------------------------

def _plot_grouped_2x2_bars(ax, data, *, dv, x_var, x_levels, hue_var, hue_levels,
                           palette, hue_label, ylabel, title=None, ylim=None,
                           legend_loc="upper left"):
    """Four bars: x_var × hue_var, with between-subject SEM.

    Used for the trial-weighted 4-cell Volatility × Distractor-Presence
    overview — descriptive only; the inferential burden is in the printed F.
    """
    cell = data.groupby([x_var, hue_var], as_index=False)[dv].agg(["mean", "sem"])
    bar_w = 0.35
    xs = np.arange(len(x_levels))
    for k, hue in enumerate(hue_levels):
        sub = cell[cell[hue_var] == hue].set_index(x_var).reindex(x_levels)
        offset = (k - (len(hue_levels) - 1) / 2.0) * bar_w
        ax.bar(xs + offset, sub["mean"].values, width=bar_w,
               color=palette[hue], edgecolor="black", linewidth=0.5,
               alpha=0.85, label=hue_label[hue], zorder=1)
        ax.errorbar(xs + offset, sub["mean"].values, yerr=sub["sem"].values,
                    fmt="none", ecolor="black", elinewidth=0.8,
                    capthick=0.8, capsize=3, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x).capitalize() for x in x_levels])
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(ylim)
    if title is not None:
        ax.set_title(title, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc=legend_loc, frameon=False, fontsize=7,
              handlelength=1.2, handletextpad=0.5, borderpad=0.3)


def figure2_paradox(dat_rt, eye):
    """Three trial-pooled panels: omnibus 2×2, RT interference, capture."""
    pc.set_nature_style()

    # ---- Panel A data: trial-weighted 4-cell mean RT (V × D) ------------------
    # Each subject contributes one mean per (Volatility × Abe_Pre) cell, computed
    # by pooling all rep 1..3 present trials (and all absent trials) — i.e., the
    # exact aggregation that enters the omnibus 2×2 ANOVA in §3.1.
    cell_rt = dat_rt.groupby(["sub", "Volatility", "Abe_Pre"], as_index=False).agg(
        rt_ms=("rt_ms", "mean"))
    cell_rt = cell_rt.rename(columns={"Volatility": "volatility",
                                      "Abe_Pre": "distractor"})

    # ---- Panel B data: trial-pooled RT-defined interference -------------------
    # Each subject contributes the raw present-minus-absent mean within each
    # volatility regime. This is intentionally not rep-equal weighted.
    sub_pool = dat_rt.groupby(["sub", "Volatility", "Abe_Pre"],
                              as_index=False).agg(rt_ms=("rt_ms", "mean"))
    rt_wide = sub_pool.pivot(index=["sub", "Volatility"],
                             columns="Abe_Pre", values="rt_ms").reset_index()
    rt_wide["rt_cost"] = rt_wide["present"] - rt_wide["absent"]
    rt_cost = rt_wide[["sub", "Volatility", "rt_cost"]]
    rt_cost = rt_cost.rename(columns={"Volatility": "volatility"})

    # ---- Panel C data: oculomotor capture (first saccade to distractor) ------
    eye_present = eye[eye["dist_present"].astype(str).str.lower() == "present"].copy()
    fdfix = eye_present.groupby(["sub", "volatility"], as_index=False).agg(
        fdfix_prop=("first_fix", lambda s: (s == "Dist").mean()))

    fig, axes = plt.subplots(1, 3, figsize=(pc.FIG_WIDTH_DOUBLE, 3.4))

    # ---- Panel A -------------------------------------------------------------
    _plot_grouped_2x2_bars(
        axes[0], cell_rt, dv="rt_ms",
        x_var="distractor", x_levels=["absent", "present"],
        hue_var="volatility", hue_levels=VOL_ORDER, palette=COL_VOL,
        hue_label=VOL_LABEL,
        ylabel="Reaction time (ms)",
        title="A  Trial-weighted mean RT",
        ylim=(0, 1500))

    # ---- Panel B -------------------------------------------------------------
    plot_paired_bars(
        axes[1], rt_cost, "rt_cost",
        ylabel="Interference (present − absent, ms)",
        title="B  Trial-pooled RT interference",
        ylim=(-30, 380))
    axes[1].axhline(0, color="black", linewidth=0.5, zorder=0)

    # ---- Panel C -------------------------------------------------------------
    plot_paired_bars(
        axes[2], fdfix, "fdfix_prop",
        ylabel="First saccade to distractor (proportion)",
        title="C  Oculomotor capture",
        ylim=(0, 0.92))

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig2_paradox.png", dpi=300)
    fig.savefig(FIG_DIR / "fig2_paradox.pdf")
    plt.close(fig)
    print("  fig2_paradox.{png,pdf}")


def figure3_absent_profile(dat_rt, dat_er, eye):
    """Primary distractor-absent volatility profile.

    The figure visualises the five-measure family used for the repetition-
    unconfounded high-versus-low volatility contrast in §3.6.
    """
    pc.set_nature_style()

    eye_absent = eye[eye["dist_present"].astype(str).str.lower() == "absent"].copy()

    rt_absent = dat_rt[dat_rt["Abe_Pre"] == "absent"].groupby(
        ["sub", "Volatility"], as_index=False).agg(rt_ms=("rt_ms", "mean"))
    rt_absent = rt_absent.rename(columns={"Volatility": "volatility"})

    er_absent = dat_er[dat_er["Abe_Pre"] == "absent"].groupby(
        ["sub", "Volatility"], as_index=False).agg(
            er=("correct", lambda s: (1 - s.mean()) * 100)
        )
    er_absent = er_absent.rename(columns={"Volatility": "volatility"})

    tar_latency = eye_absent.groupby(["sub", "volatility"], as_index=False).agg(
        tar_latency=("tar_latency", "mean")
    ).dropna()
    fix_count = eye_absent.groupby(["sub", "volatility"], as_index=False).agg(
        snfix=("snfix", "mean")
    ).dropna()
    final_dwell = eye_absent.groupby(["sub", "volatility"], as_index=False).agg(
        final_target_dwell_time=("final_target_dwell_time", "mean")
    ).dropna()

    panels = [
        (rt_absent, "rt_ms", "Reaction time (ms)", "A  Response time", (700, 1300), "ms"),
        (er_absent, "er", "Error rate (%)", "B  Error rate", (0, 6), "pp"),
        (tar_latency, "tar_latency", "Target latency (ms)", "C  Target acquisition", (200, 510), "ms"),
        (fix_count, "snfix", "Total fixations", "D  Search prolongation", (1.3, 3.7), "fix"),
        (final_dwell, "final_target_dwell_time", "Final-target dwell (ms)", "E  Verification dwell", (200, 800), "ms"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(pc.FIG_WIDTH_DOUBLE, 5.3))
    axes = axes.ravel()

    for ax, (data, dv, ylabel, title, ylim, _) in zip(axes[:5], panels):
        plot_paired_bars(ax, data, dv, ylabel=ylabel, title=title, ylim=ylim)

    # Panel F: compact signed effect summary. Native-unit annotations preserve
    # interpretability while the shared x-axis uses within-subject dz units.
    ax = axes[5]
    summary_rows = []
    for data, dv, ylabel, _, _, unit in panels:
        wide = data.pivot(index="sub", columns="volatility", values=dv).reindex(columns=VOL_ORDER)
        diff = wide["high"] - wide["low"]
        mean_raw = diff.mean()
        sd_diff = diff.std(ddof=1)
        dz = mean_raw / sd_diff
        ci = 1.96 * diff.sem() / sd_diff
        summary_rows.append((ylabel, dz, dz - ci, dz + ci, mean_raw, unit))

    y = np.arange(len(summary_rows))
    means = np.array([row[1] for row in summary_rows])
    lows = np.array([row[2] for row in summary_rows])
    highs = np.array([row[3] for row in summary_rows])
    labels = ["RT", "Error", "Target\nlatency", "Fixations", "Final\ndwell"]

    ax.axvline(0, color="black", linewidth=0.6)
    for i, (mean, lo, hi) in enumerate(zip(means, lows, highs)):
        color = COL_VOL["high"] if mean >= 0 else COL_VOL["low"]
        ax.plot([lo, hi], [i, i], color=color, linewidth=1.4)
        ax.scatter(mean, i, color=color, edgecolor="white", linewidth=0.5, s=28, zorder=3)
        raw = summary_rows[i][4]
        unit = summary_rows[i][5]
        if unit == "ms":
            native = f"{raw:+.0f} {unit}"
        else:
            native = f"{raw:+.1f} {unit}"
        ax.text(0.92, i, native, va="center", ha="left", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("High − low volatility (paired dz)")
    ax.set_xlim(-0.95, 1.35)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.set_title("F  Paired contrasts", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=1.3, h_pad=1.4)
    fig.savefig(FIG_DIR / "fig3_absent_profile.png", dpi=300)
    fig.savefig(FIG_DIR / "fig3_absent_profile.pdf")
    plt.close(fig)
    print("  fig3_absent_profile.{png,pdf}")


# ---------------------------------------------------------------------------
# Figure 5 — Computational modelling
# ---------------------------------------------------------------------------

def _stack_draws(arr):
    return np.asarray(arr).reshape(-1)


def _compute_cell_v_samples(idata):
    """For M1, recover cell-level drift posteriors:
        v_high_absent = v_Intercept
        v_high_present = v_Intercept + v_abepre
        v_low_absent  = v_Intercept + v_volatility
        v_low_present = v_Intercept + v_abepre + v_volatility + v_volatility:abepre
    Returns dict of 1D arrays (chain*draw long).
    """
    p = idata.posterior
    intercept = _stack_draws(p["v_Intercept"])
    abepre = _stack_draws(p["v_abepre"].squeeze("v_abepre_dim", drop=True))
    vol = _stack_draws(p["v_volatility"].squeeze("v_volatility_dim", drop=True))
    inter = _stack_draws(p["v_volatility:abepre"].squeeze("v_volatility:abepre_dim", drop=True))

    return {
        "high_absent": intercept,
        "high_present": intercept + abepre,
        "low_absent":  intercept + vol,
        "low_present": intercept + abepre + vol + inter,
    }


def _compute_cell_a_samples(idata):
    p = idata.posterior
    intercept = _stack_draws(p["a_Intercept"])
    vol = _stack_draws(p["a_volatility"].squeeze("a_volatility_dim", drop=True))
    return {
        "high": np.exp(intercept),
        "low": np.exp(intercept + vol),
    }


def _load_vkf_comparison() -> pd.DataFrame:
    """Load reduced VKF model comparison, preferring the full multi-start run."""
    for directory in [VKF_DIR, VKF_FAST_DIR]:
        path = directory / "model_comparison_subjectwise.csv"
        if path.exists():
            comp = pd.read_csv(path)
            comp["source_dir"] = directory.name
            return comp
    raise FileNotFoundError("No reduced VKF model comparison file found.")


def figure5_modeling():
    pc.set_nature_style()

    m1_path = DDM_DIR / "M1_idata.nc"
    m2_path = DDM_DIR / "M2_idata.nc"
    if not (m1_path.exists() and m2_path.exists()):
        print(
            "[figure5_modeling] Skipping — HSSM InferenceData (.nc) files not found.\n"
            f"  Expected: {m1_path} and {m2_path}\n"
            "  Run `uv run python code/fit_hssm_ddm_three_level.py` first to (re)generate them.\n"
            "  (The pre-rendered fig5_modeling.{png,pdf} are shipped under figures/.)"
        )
        return

    m1 = az.from_netcdf(m1_path)
    m2 = az.from_netcdf(m2_path)
    loo = pd.read_csv(DDM_DIR / "loo_comparison.csv", index_col=0)
    vkf = _load_vkf_comparison()

    v_cells = _compute_cell_v_samples(m1)
    a_cells = _compute_cell_a_samples(m2)

    fig, axes = plt.subplots(2, 2, figsize=(pc.FIG_WIDTH_DOUBLE, 6.0))
    axes = axes.ravel()

    # --- Panel A: present-trial drift posteriors ---
    ax = axes[0]
    bins = 60
    for vol, samples_key in [("low", "low_present"), ("high", "high_present")]:
        ax.hist(v_cells[samples_key], bins=bins, density=True, alpha=0.55,
                color=COL_VOL[vol], edgecolor="white", linewidth=0.3,
                label=VOL_LABEL[vol])
        m = v_cells[samples_key].mean()
        ax.axvline(m, color=COL_VOL[vol], linestyle="--", linewidth=1.0)

    delta = v_cells["high_present"] - v_cells["low_present"]
    p_neg = (delta < 0).mean()
    ax.set_xlabel("Drift rate v (present trials)")
    ax.set_ylabel("Posterior density")
    ax.set_title("A  Drift v (M1)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.text(0.02, 0.65,
            f"Δv (high−low) = {delta.mean():.2f}\n[{np.percentile(delta, 2.5):.2f}, "
            f"{np.percentile(delta, 97.5):.2f}]\nP(Δ<0) = {p_neg:.2f}",
            transform=ax.transAxes, fontsize=7, va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="lightgray", linewidth=0.4))
    ax.spines[["top", "right"]].set_visible(False)

    # --- Panel B: boundary posteriors ---
    ax = axes[1]
    for vol in ["low", "high"]:
        ax.hist(a_cells[vol], bins=bins, density=True, alpha=0.55,
                color=COL_VOL[vol], edgecolor="white", linewidth=0.3,
                label=VOL_LABEL[vol])
        ax.axvline(a_cells[vol].mean(), color=COL_VOL[vol],
                   linestyle="--", linewidth=1.0)

    a_ratio = a_cells["high"] / a_cells["low"]
    ax.set_xlabel("Decision boundary a")
    ax.set_ylabel("Posterior density")
    ax.set_title("B  Boundary a (M2)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.text(0.55, 0.7,
            f"a_high / a_low\n= {a_ratio.mean():.2f}\n"
            f"[{np.percentile(a_ratio, 2.5):.2f}, {np.percentile(a_ratio, 97.5):.2f}]",
            transform=ax.transAxes, fontsize=7, va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="lightgray", linewidth=0.4))
    ax.spines[["top", "right"]].set_visible(False)

    # Unified labels & colors for Panels C (HSSM) and D (VKF).
    # Row order top→bottom: Full, Drift-only, Boundary-only, Null.
    UNIFIED_DISPLAY = ["Full", "Drift-only", "Boundary-only", "Null"]
    UNIFIED_COLORS = {
        "Full": "#003F5C",          # dark blue
        "Drift-only": "#7A5195",    # purple
        "Boundary-only": "#D3A857", # gold
        "Null": "#999999",          # gray
    }
    HSSM_KEY = {"M3": "Full", "M1": "Drift-only", "M2": "Boundary-only", "M0": "Null"}
    VKF_KEY = {
        "Mva_drift_boundary": "Full",
        "Mv_drift": "Drift-only",
        "Ma_boundary": "Boundary-only",
        "M0_gain_only": "Null",
    }

    # --- Panel C: HSSM LOO Δelpd vs full model ---
    ax = axes[2]
    hssm_order_codes = ["M3", "M1", "M2", "M0"]  # top→bottom
    loo_sorted = loo.reindex(hssm_order_codes)
    elpd = loo_sorted["elpd_loo"]
    delta = elpd - elpd.loc["M3"]
    delta_se = loo_sorted["dse"]

    panel_c_labels = [HSSM_KEY[m] for m in hssm_order_codes]
    panel_c_colors = [UNIFIED_COLORS[lab] for lab in panel_c_labels]
    y_c = np.arange(len(loo_sorted))
    ax.barh(y_c, delta.values, color=panel_c_colors,
            edgecolor="black", linewidth=0.5, alpha=0.9)
    ax.errorbar(delta.values, y_c,
                xerr=delta_se.values, fmt="none",
                ecolor="black", elinewidth=0.8, capthick=0.8, capsize=3)
    ax.set_yticks(y_c)
    ax.set_yticklabels(panel_c_labels)
    ax.invert_yaxis()  # Full at top
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Δelpd_loo  vs Full (M3)")
    ax.set_title("C  HSSM model comparison", loc="left", fontweight="bold")
    xmax = max(80, abs(delta.min()) * 0.06)
    ax.set_xlim(delta.min() * 1.15, xmax)
    for i, m in enumerate(hssm_order_codes):
        w = loo_sorted.loc[m, "weight"]
        x = delta.iloc[i]
        if x == 0:  # Full (reference): annotate to the right
            ax.text(xmax * 0.05, i, f"w = {w:.2f}", va="center", ha="left", fontsize=7)
        else:
            ax.text(-15, i, f"w = {w:.2f}", va="center", ha="right", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)

    # --- Panel D: reduced VKF drift/boundary RT comparison ---
    ax = axes[3]
    vkf_order_codes = ["Mva_drift_boundary", "Mv_drift", "Ma_boundary", "M0_gain_only"]
    vkf_plot = vkf.set_index("model").reindex(vkf_order_codes).dropna(subset=["delta_aic"])
    panel_d_labels = [VKF_KEY[m] for m in vkf_plot.index]
    panel_d_colors = [UNIFIED_COLORS[lab] for lab in panel_d_labels]
    y_d = np.arange(len(vkf_plot))
    ax.barh(y_d, vkf_plot["delta_aic"].values, color=panel_d_colors,
            edgecolor="black", linewidth=0.5, alpha=0.9)
    ax.set_yticks(y_d)
    ax.set_yticklabels(panel_d_labels)
    ax.invert_yaxis()  # Full at top
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("ΔAIC vs best VKF model")
    ax.set_title("D  VKF state-coupling comparison", loc="left", fontweight="bold")
    xmax = max(10, vkf_plot["delta_aic"].max() * 1.08)
    ax.set_xlim(0, xmax)
    for i, val in enumerate(vkf_plot["delta_aic"].values):
        label = "best" if abs(val) < 1e-8 else f"{val:.0f}"
        ax.text(min(val + xmax * 0.02, xmax * 0.96), i, label,
                va="center", ha="left", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_modeling.png", dpi=300)
    fig.savefig(FIG_DIR / "fig5_modeling.pdf")
    plt.close(fig)
    print("  fig5_modeling.{png,pdf}")


# ---------------------------------------------------------------------------
# Figure 4 — Learning dynamics
# ---------------------------------------------------------------------------

def figure4_learning(dat_rt, eye):
    pc.set_nature_style()

    # L1 capture across repetitions (present trials only — dist_rep>=1)
    eye_present = eye[(eye["dist_present"].astype(str).str.lower() == "present") &
                      (eye["dist_rep"].between(1, 3))].copy()
    eye_present["fdfix"] = (eye_present["first_fix"] == "Dist").astype(float)

    # Target latency across repetitions (present trials only)
    tarlat = eye_present.dropna(subset=["tar_latency"])

    # RT cost across repetitions: present(rep) − absent baseline (within sub × vol)
    rt = dat_rt.copy()
    rt["volatility"] = rt["Volatility"]
    rt["dist_rep"] = rt["Dist_repe"]
    absent_baseline = rt[rt["Abe_Pre"] == "absent"].groupby(
        ["sub", "volatility"], as_index=False).agg(rt_absent=("rt_ms", "mean"))
    present = rt[(rt["Abe_Pre"] == "present") & (rt["dist_rep"].between(1, 3))]
    cell_rt = present.groupby(["sub", "volatility", "dist_rep"], as_index=False).agg(
        rt_present=("rt_ms", "mean"))
    cost = cell_rt.merge(absent_baseline, on=["sub", "volatility"])
    cost["rt_cost"] = cost["rt_present"] - cost["rt_absent"]

    fig, axes = plt.subplots(1, 3, figsize=(pc.FIG_WIDTH_DOUBLE, 3.2))

    plot_repetition_lines(axes[0], eye_present, "fdfix",
                          ylabel="First saccade to distractor\n(proportion)",
                          title="A")
    plot_repetition_lines(axes[1], tarlat, "tar_latency",
                          ylabel="Target latency (ms)",
                          title="B")
    plot_repetition_lines(axes[2], cost, "rt_cost",
                          ylabel="RT interference (present − absent, ms)",
                          title="C")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_learning.png", dpi=300)
    fig.savefig(FIG_DIR / "fig4_learning.pdf")
    plt.close(fig)
    print("  fig4_learning.{png,pdf}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    print("Loading data...")
    dat_rt, dat_er = load_behavior()
    eye = load_eye()
    print(f"  RT trials = {len(dat_rt)}, ER trials = {len(dat_er)}, "
          f"eye trials = {len(eye)}, n_subj = {eye['sub'].nunique()}")

    print("Generating figures...")
    figure2_paradox(dat_rt, eye)
    figure3_absent_profile(dat_rt, dat_er, eye)
    figure4_learning(dat_rt, eye)
    figure5_modeling()
    print(f"All figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
