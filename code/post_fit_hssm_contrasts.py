"""Post-fit cell-level contrast extraction for the HSSM DDM models.

Loads each model's saved InferenceData (.nc) and computes the cell-level
contrasts reported in the manuscript directly from posterior arithmetic on
the named coefficients (rather than substring-matching variable names, which
is fragile under bambi's interaction naming).

Outputs a JSON summary and a markdown table to:
    results/modeling_hssm_three_level_full/cell_contrasts.{json,md}
"""
from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import numpy as np


OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "modeling_hssm_three_level_full"
MODELS = ["M0", "M1", "M2", "M3"]


def _hdi(arr: np.ndarray, prob: float = 0.95) -> tuple[float, float]:
    lo = (1 - prob) / 2
    hi = 1 - lo
    return float(np.quantile(arr, lo)), float(np.quantile(arr, hi))


def _summary(arr: np.ndarray) -> dict:
    arr = arr.reshape(-1)
    lo, hi = _hdi(arr)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr)),
        "hdi_2.5": lo,
        "hdi_97.5": hi,
        "p_gt_0": float(np.mean(arr > 0)),
        "p_lt_0": float(np.mean(arr < 0)),
    }


def _get(post, name: str):
    """Return posterior array or None.

    Squeezes singleton dims (e.g. arviz adds a length-1 dim for scalar
    coefficients with categorical level subscripts).
    """
    if name not in post.data_vars:
        return None
    arr = post[name].values
    return np.squeeze(arr)


def cell_contrasts(idata: az.InferenceData, model: str) -> dict:
    """Compute cell-level contrasts from raw coefficient posteriors.

    Coding convention discovered from the saved fits:
      - reference levels: volatility=high, abepre=absent
      - coefficients in summary appear with NON-reference level in name:
        e.g. v_volatility[low] = v(low,absent) - v(high,absent)
        v_abepre[present] = v(high,present) - v(high,absent)
        v_volatility:abepre[low, present] = interaction term
    """
    post = idata.posterior

    out = {"model": model, "cell_v": {}, "cell_a": {}, "cell_t": {}, "contrasts": {}}

    # ===== v (drift) =====
    # Posterior var names don't include [level] suffix; that's only in the
    # summary CSV. The [low] / [present] level appears in the var name as
    # part of arviz's coordinate formatting, but the data_var key is the bare
    # term (e.g., "v_volatility").
    v_int = _get(post, "v_Intercept")               # high, absent
    v_vol_low = _get(post, "v_volatility")          # low - high (on absent)
    v_abe_pre = _get(post, "v_abepre")              # present - absent (on high)
    v_int_xa = _get(post, "v_volatility:abepre")    # interaction

    if v_int is not None:
        v_high_abs = v_int
        v_low_abs = v_int + (v_vol_low if v_vol_low is not None else 0)
        v_high_pre = v_int + (v_abe_pre if v_abe_pre is not None else 0)
        v_low_pre = (v_int
                     + (v_vol_low if v_vol_low is not None else 0)
                     + (v_abe_pre if v_abe_pre is not None else 0)
                     + (v_int_xa if v_int_xa is not None else 0))

        out["cell_v"]["high_absent"] = _summary(v_high_abs)
        out["cell_v"]["low_absent"] = _summary(v_low_abs)
        out["cell_v"]["high_present"] = _summary(v_high_pre)
        out["cell_v"]["low_present"] = _summary(v_low_pre)

        out["contrasts"]["v_high_minus_low_absent"] = _summary(v_high_abs - v_low_abs)
        out["contrasts"]["v_high_minus_low_present"] = _summary(v_high_pre - v_low_pre)
        out["contrasts"]["v_present_minus_absent_high"] = _summary(v_high_pre - v_high_abs)
        out["contrasts"]["v_present_minus_absent_low"] = _summary(v_low_pre - v_low_abs)

    # ===== a (boundary, log link) =====
    a_int = _get(post, "a_Intercept")        # log a, high
    a_vol_low = _get(post, "a_volatility")   # log a_low - log a_high

    if a_int is not None:
        a_high_log = a_int
        a_low_log = a_int + (a_vol_low if a_vol_low is not None else 0)

        out["cell_a"]["high_log"] = _summary(a_high_log)
        out["cell_a"]["low_log"] = _summary(a_low_log)
        out["cell_a"]["high"] = _summary(np.exp(a_high_log))
        out["cell_a"]["low"] = _summary(np.exp(a_low_log))

        out["contrasts"]["a_high_minus_low_log"] = _summary(a_high_log - a_low_log)
        out["contrasts"]["a_high_div_low"] = _summary(np.exp(a_high_log) / np.exp(a_low_log))

    # ===== t (non-decision time, log link) =====
    t_int = _get(post, "t_Intercept")
    t_vol_low = _get(post, "t_volatility")

    if t_int is not None:
        t_high_log = t_int
        t_low_log = t_int + (t_vol_low if t_vol_low is not None else 0)

        out["cell_t"]["high_log"] = _summary(t_high_log)
        out["cell_t"]["low_log"] = _summary(t_low_log)
        out["cell_t"]["high_sec"] = _summary(np.exp(t_high_log))
        out["cell_t"]["low_sec"] = _summary(np.exp(t_low_log))

        out["contrasts"]["t_high_minus_low_log"] = _summary(t_high_log - t_low_log)

    return out


def format_md_table(all_results: dict) -> str:
    lines = ["# HSSM DDM Cell-Level Contrasts (post-fit re-extraction)\n"]
    for model, res in all_results.items():
        lines.append(f"## {model}\n")
        if not res.get("contrasts"):
            lines.append("(no varying parameters)\n")
            continue
        lines.append("| Contrast | Mean | SD | 95% HDI | p_gt_0 |")
        lines.append("|:--|:--|:--|:--|:--|")
        for cname, cstats in res["contrasts"].items():
            lines.append(
                f"| {cname} | {cstats['mean']:+.4f} | {cstats['sd']:.4f} | "
                f"[{cstats['hdi_2.5']:+.4f}, {cstats['hdi_97.5']:+.4f}] | "
                f"{cstats['p_gt_0']:.3f} |"
            )
        lines.append("")
        if "cell_v" in res and res["cell_v"]:
            lines.append("**v cell means:**")
            for cell, stats in res["cell_v"].items():
                lines.append(f"  - v_{cell}: {stats['mean']:+.3f} (sd {stats['sd']:.3f})")
        if "cell_a" in res and res["cell_a"]:
            lines.append("**a (boundary) cell means:**")
            for cell, stats in res["cell_a"].items():
                lines.append(f"  - a_{cell}: {stats['mean']:+.3f} (sd {stats['sd']:.3f})")
        if "cell_t" in res and res["cell_t"]:
            lines.append("**t (non-decision time) cell means:**")
            for cell, stats in res["cell_t"].items():
                lines.append(f"  - t_{cell}: {stats['mean']:+.3f} (sd {stats['sd']:.3f})")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    all_results = {}
    for model in MODELS:
        nc_path = OUT_DIR / f"{model}_idata.nc"
        if not nc_path.exists():
            print(f"  {model}: not found, skipping")
            continue
        idata = az.from_netcdf(nc_path)
        all_results[model] = cell_contrasts(idata, model)
        print(f"  {model}: extracted {len(all_results[model]['contrasts'])} contrasts")

    json_path = OUT_DIR / "cell_contrasts.json"
    md_path = OUT_DIR / "cell_contrasts.md"
    with json_path.open("w") as f:
        json.dump(all_results, f, indent=2)
    with md_path.open("w") as f:
        f.write(format_md_table(all_results))
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
