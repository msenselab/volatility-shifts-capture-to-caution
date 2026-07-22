"""Reviewer 1, comment 1.1 and minor comment 1.1: present-trial first-saccade latency.

Reviewer 1 asks whether first-saccade *reaction time* was examined in addition to
the proportion of first saccades landing on the distractor, and what it would look
like plotted in the same fashion as Figure 4 (i.e. by same-location run position).

The existing `first_saccade_latency_audit.py` covers distractor-ABSENT trials only.
This script supplies the present-trial counterpart:

* first-saccade latency by Volatility x Repetition (run position 1-3), overall;
* the same, split by whether the first saccade landed on the distractor or the
  target, because latency and destination can trade off against one another;
* the matched-repetition capture proportion alongside, so the two readouts of the
  same first saccade can be compared directly.

If volatility modulated early oculomotor priority, the capture *null* at matched
repetition should be accompanied by some other first-saccade signature. If instead
the first saccade is unaffected and volatility acts post-selectively, latency should
track capture in showing no volatility effect at matched repetition.

Outputs:
  results/report/first_saccade_latency_by_repetition.md
  figures/figS3_present_first_saccade_latency.{png,pdf}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
import pingouin as pg
from statsmodels.stats.anova import AnovaRM

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EYE_CSV = ROOT / "data/eyetracking_all_recovered.csv"
OUT_DIR = ROOT / "results/report"
OUT_MD = OUT_DIR / "first_saccade_latency_by_repetition.md"
FIG_DIR = ROOT / "figures"
FIG_STEM = FIG_DIR / "figS3_present_first_saccade_latency"

EXC = ["7", "14", "17"]
MAX_REP = 3

# Match the palette used by the existing Figure 3 (fig3_learning).
COLORS = {"high": "#3B4CA8", "low": "#F4643C"}
MARKERS = {"high": "o", "low": "s"}


def load_present() -> pd.DataFrame:
    raw = pd.read_csv(EYE_CSV)
    raw["sub"] = raw["sub"].astype(str).str.replace(r"\D", "", regex=True)
    raw = raw[~raw["sub"].isin(EXC)].copy()
    if "outlier" in raw.columns:
        raw = raw[raw["outlier"] == 0].copy()
    raw = raw[raw["correct"] == 1].copy()
    raw = raw[raw["dist_rep"] <= MAX_REP].copy()
    raw["volatility"] = raw["volatility"].astype(str).str.lower()

    present = raw[raw["dist_present"].astype(str).str.lower() == "present"].copy()
    present["rep"] = present["dist_rep"].clip(upper=MAX_REP).astype(int)
    present["first_fix"] = present["first_fix"].astype(str)
    present["first_fix_latency"] = pd.to_numeric(
        present["first_fix_latency"], errors="coerce"
    )
    present.loc[present["first_fix_latency"] < 0, "first_fix_latency"] = pd.NA
    return present


def latency_cells(present: pd.DataFrame, dest: str | None = None) -> pd.DataFrame:
    d = present.dropna(subset=["first_fix_latency"]).copy()
    if dest is not None:
        d = d[d["first_fix"] == dest]
    return d.groupby(["sub", "volatility", "rep"], as_index=False).agg(
        value=("first_fix_latency", "mean")
    )


def capture_cells(present: pd.DataFrame) -> pd.DataFrame:
    d = present.dropna(subset=["first_fix"]).copy()
    d["is_dist"] = (d["first_fix"] == "Dist").astype(int)
    return d.groupby(["sub", "volatility", "rep"], as_index=False).agg(
        value=("is_dist", "mean")
    )


def balanced(c: pd.DataFrame) -> pd.DataFrame:
    n = c.groupby("sub").size()
    return c[c["sub"].isin(n[n == n.max()].index)]


def anova(c: pd.DataFrame) -> dict:
    b = balanced(c)
    tbl = AnovaRM(b, depvar="value", subject="sub", within=["volatility", "rep"]).fit().anova_table
    out = {"n": b["sub"].nunique()}
    for key, label in [("volatility", "vol"), ("rep", "rep"), ("volatility:rep", "int")]:
        r = tbl.loc[key]
        out[label] = (float(r["F Value"]), float(r["Num DF"]), float(r["Den DF"]), float(r["Pr > F"]))
    return out


def gaps(c: pd.DataFrame) -> list[dict]:
    rows = []
    for r in sorted(c["rep"].unique()):
        w = c[c["rep"] == r].pivot(index="sub", columns="volatility", values="value").dropna()
        diff = w["high"] - w["low"]
        t = pg.ttest(w["high"], w["low"], paired=True)
        rows.append({
            "rep": int(r), "n": len(w),
            "high": w["high"].mean(), "low": w["low"].mean(), "gap": diff.mean(),
            "t": float(t["T"].iloc[0]), "p": float(t["p-val"].iloc[0]),
            "dz": diff.mean() / diff.std(ddof=1),
        })
    return rows


def equivalence(c: pd.DataFrame, bound_dz: float = 0.5) -> dict:
    """TOST on the collapsed volatility contrast, matching the manuscript's policy."""
    w = (c.groupby(["sub", "volatility"], as_index=False)["value"].mean()
          .pivot(index="sub", columns="volatility", values="value").dropna())
    diff = w["high"] - w["low"]
    bound = bound_dz * diff.std(ddof=1)
    res = pg.tost(w["high"], w["low"], bound=bound, paired=True)
    bf = pg.bayesfactor_ttest(
        float(pg.ttest(w["high"], w["low"], paired=True)["T"].iloc[0]), len(w), paired=True
    )
    return {"p": float(res["pval"].iloc[0]), "bound_ms": bound, "bf01": 1 / float(bf), "n": len(w)}


def fmt(f: tuple) -> str:
    F, df1, df2, p = f
    return f"F({df1:.0f}, {df2:.0f}) = {F:.2f}, p = {p:.4f}"


def make_figure(panels: list[tuple[str, pd.DataFrame, str]]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6))
    for ax, (title, c, ylab) in zip(axes, panels):
        for vol in ("low", "high"):
            g = c[c["volatility"] == vol].groupby("rep")["value"]
            m, se = g.mean(), g.sem()
            ax.errorbar(m.index, m.values, yerr=se.values, label=f"{vol.capitalize()} volatility",
                        color=COLORS[vol], marker=MARKERS[vol], capsize=3, lw=1.8,
                        ms=7, mec="white", mew=1.0, ls="--")
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.set_xlabel("Same-location run position")
        ax.set_ylabel(ylab)
        ax.set_xticks([1, 2, 3])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIG_STEM}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    present = load_present()

    overall = latency_cells(present)
    to_dist = latency_cells(present, "Dist")
    to_tgt = latency_cells(present, "Target")
    cap = capture_cells(present)

    L = [
        "# Present-trial first-saccade latency by repetition (Reviewer 1, comments 1.1 / minor 1.1)",
        "",
        f"Sample: n = {present['sub'].nunique()} (subjects {', '.join(EXC)} excluded), "
        "distractor-present correct trials, same-location run position 1-3.",
        "",
        "Reviewer 1 asks whether first-saccade latency behaves like the first-saccade "
        "*destination* measure in Figure 4. The three latency panels below are the "
        "direct analogue, with matched-repetition capture repeated for comparison.",
        "",
    ]

    blocks = [
        ("First-saccade latency, all first saccades (ms)", overall),
        ("First-saccade latency, saccades landing on the distractor (ms)", to_dist),
        ("First-saccade latency, saccades landing on the target (ms)", to_tgt),
        ("First-saccade-to-distractor proportion (capture)", cap),
    ]

    for name, c in blocks:
        a = anova(c)
        L += [f"## {name}", "",
              "| run position | n | high | low | high − low | t | p | dz |",
              "|---|---|---|---|---|---|---|---|"]
        for g in gaps(c):
            L.append(
                f"| {g['rep']}{'+' if g['rep'] == MAX_REP else ''} | {g['n']} | "
                f"{g['high']:.3f} | {g['low']:.3f} | {g['gap']:+.3f} | "
                f"{g['t']:+.3f} | {g['p']:.4f} | {g['dz']:+.3f} |"
            )
        L += ["",
              f"- Volatility: {fmt(a['vol'])}",
              f"- Run position: {fmt(a['rep'])}",
              f"- Volatility x Run position: {fmt(a['int'])}",
              ""]

    eq = equivalence(overall)
    L += ["## Equivalence test on the latency volatility contrast", "",
          f"Following the manuscript's equivalence policy, the collapsed high-vs-low "
          f"first-saccade latency contrast was evaluated with a paired TOST at a SESOI "
          f"of dz = 0.5 (= {eq['bound_ms']:.1f} ms) and a default JZS Bayes factor "
          f"(n = {eq['n']}).",
          "",
          f"- TOST p = {eq['p']:.4f}"
          + ("  (statistically equivalent within the SESOI)" if eq["p"] < 0.05
             else "  (**not** equivalent — the null is uninformative at this bound)"),
          f"- BF01 = {eq['bf01']:.2f}",
          ""]

    make_figure([
        ("A  All first saccades", overall, "First-saccade latency (ms)"),
        ("B  Landing on distractor", to_dist, "First-saccade latency (ms)"),
        ("C  Capture proportion", cap, "First saccade to distractor"),
    ])
    L += ["## Figure", "",
          f"Written to `figures/{FIG_STEM.name}.png` / `.pdf` — the "
          "Figure-4-style plot Reviewer 1 asks for.", ""]

    OUT_MD.write_text("\n".join(L))
    print(f"wrote {OUT_MD}")
    print(f"wrote {FIG_STEM}.png")


if __name__ == "__main__":
    main()
