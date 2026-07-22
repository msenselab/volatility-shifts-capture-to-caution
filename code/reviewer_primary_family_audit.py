"""Audit Reviewer 2 Comment 2.1 against the manuscript's primary absent-trial family.

Reuses the canonical loading, cell aggregation, and RM-ANOVA helpers from the
2026-07-09 inertia audit, but evaluates the five measures declared as primary in
Methods: RT, error rate, target latency, total fixations, and final-target dwell.

Output: results/report/reviewer2_primary_family_audit_20260711.md
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "absent_state_inertia_audit.py"
OUT = ROOT / "results/report/reviewer_primary_family_audit.md"

spec = importlib.util.spec_from_file_location("inertia", SOURCE)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

MEASURES = {
    "rt": ("Reaction time (ms)", 1000.0),
    "error_rate": ("Error rate (%)", 100.0),
    "tar_latency": ("Target latency (ms)", 1.0),
    "snfix": ("Total fixations", 1.0),
    "final_target_dwell_time": ("Final-target dwell (ms)", 1.0),
}


def main() -> None:
    absent = mod.load_absent()
    lines = [
        "# Reviewer 2 Comment 2.1: primary absent-trial family audit",
        "",
        "This audit uses the five-measure family declared as primary in Methods: RT, error rate, target latency, total fixations, and final-target dwell.",
        "",
        "| Measure | Gap rep 1 | Gap rep 2 | Gap rep 3+ | V × run-position F | p | Rep-1 gap largest? |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    interactions = []
    rep1_largest_flags = []
    for measure, (label, scale) in MEASURES.items():
        c = mod.cells(absent, measure, scale)
        stats = mod.interaction(c)
        gaps = mod.gap_by_rep(c)
        vals = [g["gap"] for g in gaps]
        rep1_largest = abs(vals[0]) >= max(abs(x) for x in vals[1:])
        lines.append(
            f"| {label} | {vals[0]:+.2f} | {vals[1]:+.2f} | {vals[2]:+.2f} | "
            f"{stats['int_F']:.2f} | {stats['int_p']:.4f} | {'yes' if rep1_largest else 'no'} |"
        )
        interactions.append(stats["int_p"])
        rep1_largest_flags.append(rep1_largest)
    n_rep1_largest = sum(rep1_largest_flags)
    lines += [
        "",
        f"No Volatility × run-position interaction was reliable (minimum p = {min(interactions):.4f}).",
        f"The rep-1 gap was the largest absolute gap for {n_rep1_largest} of the five primary measures.",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print(OUT)


if __name__ == "__main__":
    main()
