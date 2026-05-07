"""
Behavioral analysis for the volatility-in-suppression study.

Produces the statistical tables that back the manuscript:
1. Trial-pooled Volatility × Distractor ANOVAs on RT and ER (§3.1).
2. Distractor-repetition ANOVAs on RT/ER cost (§3.5, §3.8).
3. Inter-trial switch costs (PP/AP/PA/AA) ANOVAs (§S4).

Usage:
    uv run python code/analyze_behavior.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pingouin as pg
import stats_helpers as sh

# ============================================================================
# Configuration
# ============================================================================

# Default excluded subjects (performance outliers identified in original study)
DEFAULT_EXCLUDED_SUBS = ['7', '14', '17']

# RT filtering bounds (seconds)
RT_MIN = 0.150  # 150ms - anticipatory response cutoff
RT_MAX = 4.000  # 4000ms - lapse cutoff

# Maximum distractor repetition level to include
# Method screens sequences for runs of length >= 3 with a 31-subsequence floor;
# rep=4 cells are sparse (high-vol median 12, min 8 trials/subject) and
# unscreened, so analyses are restricted to rep 1-3 to match the design.
MAX_DIST_REP = 3


# ============================================================================
# Data loading and preprocessing
# ============================================================================

def load_and_preprocess(
    data_path: Path,
    excluded_subs: list[str] = DEFAULT_EXCLUDED_SUBS,
    rt_min: float = RT_MIN,
    rt_max: float = RT_MAX,
    max_dist_rep: int = MAX_DIST_REP,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load behavioral data and apply preprocessing.
    
    Preprocessing steps:
    1. Exclude specified subjects
    2. Filter by Dist_repe (0 to max_dist_rep)
    3. Create separate datasets for RT analysis (correct + RT bounds + IQR)
       and ER analysis (RT bounds only)
    
    Returns:
        dat_rt: DataFrame for RT analyses (correct trials, outliers removed)
        dat_er: DataFrame for error rate analyses (all trials within RT bounds)
    """
    dat = pd.read_csv(data_path)
    
    # Ensure sub is string
    dat['sub'] = dat['sub'].astype(str)
    
    # Exclude subjects
    if excluded_subs:
        dat = dat[~dat['sub'].isin(excluded_subs)].copy()
        print(f"Excluded subjects: {excluded_subs}")
    
    # Filter by distractor repetition
    dat = dat[dat['Dist_repe'] <= max_dist_rep].copy()
    
    # Dataset for ER analysis: just RT bounds
    dat_er = dat[(dat['rt'] > rt_min) & (dat['rt'] < rt_max)].copy()
    
    # Dataset for RT analysis: correct trials + RT bounds
    dat_rt = dat[(dat['correct'] == 1) & 
                 (dat['rt'] > rt_min) & 
                 (dat['rt'] < rt_max)].copy()
    
    # Additional IQR-based outlier removal for RT
    q1, q3 = dat_rt['rt'].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    dat_rt = dat_rt[(dat_rt['rt'] >= lower) & (dat_rt['rt'] <= upper)].copy()
    
    # Convert RT to milliseconds for analyses
    dat_rt['rt_ms'] = dat_rt['rt'] * 1000
    dat_er['rt_ms'] = dat_er['rt'] * 1000
    
    # Summary
    n_total = len(dat)
    n_rt = len(dat_rt)
    print(f"Total trials (after exclusions): {n_total}")
    print(f"Trials for RT analysis: {n_rt} ({n_rt/n_total*100:.1f}%)")
    print(f"Trials for ER analysis: {len(dat_er)} ({len(dat_er)/n_total*100:.1f}%)")
    
    return dat_rt, dat_er


# ============================================================================
# Analysis 1: Global distractor effect
# ============================================================================

def analyze_global_distractor(dat_rt: pd.DataFrame, dat_er: pd.DataFrame) -> dict:
    """Analyze global distractor presence × volatility effects.
    
    2×2 within-subjects design:
    - Volatility (high vs low)
    - Distractor presence (absent vs present)
    
    DVs: RT (ms), Error rate
    """
    results = {}
    
    # --- Aggregate data ---
    rt_sub = dat_rt.groupby(['sub', 'Volatility', 'Abe_Pre'], as_index=False).agg(
        rt_ms=('rt_ms', 'mean')
    )
    
    er_sub = dat_er.groupby(['sub', 'Volatility', 'Abe_Pre'], as_index=False).agg(
        er=('correct', lambda x: 1 - x.mean())
    )
    
    # --- Statistics: RT ---
    aov_rt = sh.rm_anova(
        data=rt_sub, dv='rt_ms', within=['Volatility', 'Abe_Pre'], 
        subject='sub'
    ).round(3)
    results['aov_rt_global'] = aov_rt
    
    # Post-hoc: main effect of volatility
    post_rt_vol = sh.pairwise_tests(
        data=rt_sub, dv='rt_ms', within='Volatility', subject='sub',
        padjust='holm', effsize='cohen'
    ).round(3)
    results['post_rt_volatility'] = post_rt_vol
    
    # Post-hoc: main effect of distractor presence
    post_rt_dist = sh.pairwise_tests(
        data=rt_sub, dv='rt_ms', within='Abe_Pre', subject='sub',
        padjust='holm', effsize='cohen'
    ).round(3)
    results['post_rt_distractor'] = post_rt_dist
    
    # --- Statistics: ER ---
    aov_er = sh.rm_anova(
        data=er_sub, dv='er', within=['Volatility', 'Abe_Pre'],
        subject='sub'
    ).round(3)
    results['aov_er_global'] = aov_er

    return results


# ============================================================================
# Analysis 2: Distractor repetition effect
# ============================================================================

def analyze_repetition_effect(dat_rt: pd.DataFrame, dat_er: pd.DataFrame) -> dict:
    """Analyze distractor repetition × volatility effects.
    
    Examines how capture cost changes with repeated distractor presence.
    Cost = RT/ER when distractor present (rep 1-4) minus absent (rep 0).
    
    Note: Analysis restricted to dist_rep > 0 for the repetition ANOVA
    (dist_rep=0 is conceptually different - no distractor present).
    """
    results = {}
    
    # --- Aggregate by repetition level ---
    rt_sub = dat_rt.groupby(['sub', 'Volatility', 'Dist_repe'], as_index=False).agg(
        rt_ms=('rt_ms', 'mean')
    )
    
    er_sub = dat_er.groupby(['sub', 'Volatility', 'Dist_repe'], as_index=False).agg(
        er=('correct', lambda x: 1 - x.mean())
    )
    
    # --- Calculate costs relative to baseline (dist_rep=0) ---
    def compute_cost(df, dv, cost_name):
        """Pivot and compute cost relative to baseline."""
        wide = df.pivot(index=['sub', 'Volatility'], columns='Dist_repe', values=dv)
        wide = wide.reset_index()
        baseline = wide[0]
        for rep in range(1, MAX_DIST_REP + 1):
            if rep in wide.columns:
                wide[f'cost_{rep}'] = wide[rep] - baseline
        # Melt back to long
        cost_cols = [c for c in wide.columns if str(c).startswith('cost_')]
        cost_df = wide.melt(
            id_vars=['sub', 'Volatility'],
            value_vars=cost_cols,
            var_name='repetition',
            value_name=cost_name
        )
        cost_df['repetition'] = cost_df['repetition'].str.replace('cost_', '').astype(int)
        return cost_df
    
    rt_cost = compute_cost(rt_sub, 'rt_ms', 'rt_cost')
    er_cost = compute_cost(er_sub, 'er', 'er_cost')
    
    # --- Statistics: RT cost ---
    # ANOVA on cost values (repetition × volatility)
    aov_rt = sh.rm_anova(
        data=rt_cost, dv='rt_cost', within=['Volatility', 'repetition'],
        subject='sub'
    ).round(3)
    results['aov_rt_cost_repetition'] = aov_rt
    
    # Post-hoc: volatility
    post_rt_vol = sh.pairwise_tests(
        data=rt_cost, dv='rt_cost', within='Volatility', subject='sub',
        padjust='holm', effsize='cohen'
    ).round(3)
    results['post_rt_cost_volatility'] = post_rt_vol
    
    # Post-hoc: repetition
    post_rt_rep = sh.pairwise_tests(
        data=rt_cost, dv='rt_cost', within='repetition', subject='sub',
        padjust='holm', effsize='cohen'
    ).round(3)
    results['post_rt_cost_repetition'] = post_rt_rep
    
    # --- Statistics: ER cost ---
    aov_er = sh.rm_anova(
        data=er_cost, dv='er_cost', within=['Volatility', 'repetition'],
        subject='sub'
    ).round(3)
    results['aov_er_cost_repetition'] = aov_er

    return results


# ============================================================================
# Analysis 3: Inter-trial switch costs
# ============================================================================

def analyze_switch_costs(dat_rt: pd.DataFrame, dat_er: pd.DataFrame) -> dict:
    """Analyze inter-trial switch costs.
    
    Transitions coded as:
    - PP: present → present (distractor stayed)
    - AP: absent → present (distractor appeared)
    - PA: present → absent (distractor disappeared)
    - AA: absent → absent (distractor stayed away)
    
    Switch costs:
    - AP - PP: cost of distractor appearance
    - PA - AA: lingering cost after distractor disappears
    """
    results = {}
    
    # Filter to trials with valid attendance coding
    dat_rt_sw = dat_rt[dat_rt['dist_attendance'].notna()].copy()
    dat_er_sw = dat_er[dat_er['dist_attendance'].notna()].copy()
    
    # --- Aggregate by switch type ---
    rt_sub = dat_rt_sw.groupby(['sub', 'Volatility', 'dist_attendance'], as_index=False).agg(
        rt_ms=('rt_ms', 'mean')
    )
    
    er_sub = dat_er_sw.groupby(['sub', 'Volatility', 'dist_attendance'], as_index=False).agg(
        er=('correct', lambda x: 1 - x.mean())
    )
    
    # --- Calculate switch costs ---
    def compute_switch_cost(df, dv, cost_name):
        wide = df.pivot(index=['sub', 'Volatility'], columns='dist_attendance', values=dv)
        wide = wide.reset_index()
        
        # AP - PP: appearance cost
        wide['appearance'] = wide['AP'] - wide['PP']
        # PA - AA: lingering cost
        wide['lingering'] = wide['PA'] - wide['AA']
        
        cost_df = wide.melt(
            id_vars=['sub', 'Volatility'],
            value_vars=['appearance', 'lingering'],
            var_name='switch_type',
            value_name=cost_name
        )
        return cost_df
    
    rt_cost = compute_switch_cost(rt_sub, 'rt_ms', 'rt_cost')
    er_cost = compute_switch_cost(er_sub, 'er', 'er_cost')
    
    # --- Statistics ---
    aov_rt = sh.rm_anova(
        data=rt_cost, dv='rt_cost', within=['Volatility', 'switch_type'],
        subject='sub'
    ).round(3)
    results['aov_rt_switch'] = aov_rt
    
    aov_er = sh.rm_anova(
        data=er_cost, dv='er_cost', within=['Volatility', 'switch_type'],
        subject='sub'
    ).round(3)
    results['aov_er_switch'] = aov_er
    
    # Post-hocs
    post_rt_sw = sh.pairwise_tests(
        data=rt_cost, dv='rt_cost', within='switch_type', subject='sub',
        padjust='holm', effsize='cohen'
    ).round(3)
    results['post_rt_switch_type'] = post_rt_sw

    return results


# ============================================================================
# Report generation
# ============================================================================

def save_results(results: dict, out_dir: Path):
    """Save all statistical results to CSV and markdown summary."""
    
    # Save individual tables. Keep the row index for ANOVA tables because
    # statsmodels stores the tested effect names (e.g., Volatility, Abe_Pre,
    # interaction) in the index; dropping it makes manuscript stat-sync brittle.
    for name, df in results.items():
        if isinstance(df, pd.DataFrame):
            df.to_csv(out_dir / f'{name}.csv', index=True)
    
    # Create markdown summary
    lines = ['# Behavioral Analysis Results\n']
    
    for name, df in results.items():
        if isinstance(df, pd.DataFrame):
            lines.append(f'\n## {name.replace("_", " ").title()}\n')
            lines.append(df.to_markdown())
            lines.append('\n')
    
    (out_dir / 'results_summary.md').write_text('\n'.join(lines))


# ============================================================================
# Main
# ============================================================================

def main():
    _ROOT = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Behavioral analysis for volatility study')
    parser.add_argument('--data', type=Path, default=_ROOT / 'data' / 'behavior_all.csv',
                        help='Path to merged behavioral CSV')
    parser.add_argument('--out', type=Path, default=_ROOT / 'results' / 'behavior',
                        help='Output directory for stat tables')
    parser.add_argument('--exclude', nargs='*', default=DEFAULT_EXCLUDED_SUBS,
                        help='Subject IDs to exclude')
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    print("Loading and preprocessing data...")
    dat_rt, dat_er = load_and_preprocess(args.data, args.exclude)

    all_results = {}

    print("\n[§3.1] Trial-pooled Volatility × Distractor ANOVAs")
    results = analyze_global_distractor(dat_rt, dat_er)
    all_results.update(results)
    print(results['aov_rt_global'])

    print("\n[§3.5/§3.8] Distractor-repetition ANOVAs")
    results = analyze_repetition_effect(dat_rt, dat_er)
    all_results.update(results)
    print(results['aov_rt_cost_repetition'])

    print("\n[§S4] Inter-trial switch costs")
    results = analyze_switch_costs(dat_rt, dat_er)
    all_results.update(results)
    print(results['aov_rt_switch'])

    save_results(all_results, args.out)
    print(f"\nResults saved to: {args.out}")


if __name__ == '__main__':
    main()
