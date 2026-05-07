"""
Nature-style plotting configuration for volatility-in-suppression project.

Guidelines based on Nature journals:
- Font: Arial/Helvetica, 7-9pt for labels
- Figure width: single column 89mm (~3.5in), double 183mm (~7.2in)
- Line width: 0.5-1pt for axes, 1-2pt for data
- Colors: colorblind-friendly palette
- No chartjunk: minimal gridlines, clean spines
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# Color palettes
# ============================================================================

# Primary palette: high vs low volatility
COLORS_VOLATILITY = {
    'high': '#3B4992',  # deep blue
    'low': '#EE6A50',   # coral/orange
}

# Distractor presence
COLORS_DISTRACTOR = {
    'Present': '#5A5A5A',
    'Absent': '#B8B8B8',
    'present': '#5A5A5A',
    'absent': '#B8B8B8',
}

# Sequential for repetition levels
COLORS_REPETITION = ['#440154', '#31688E', '#35B779', '#FDE725']  # viridis-4

# Individual data points (muted)
COLOR_POINTS = '#888888'

# ============================================================================
# Nature-style rcParams
# ============================================================================

NATURE_RC = {
    # Font
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7,
    'legend.title_fontsize': 8,

    # Lines and markers
    'lines.linewidth': 1.5,
    'lines.markersize': 5,
    'patch.linewidth': 0.5,

    # Axes
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.major.size': 4,
    'ytick.major.size': 4,

    # Figure
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,

    # Legend
    'legend.frameon': False,
    'legend.borderpad': 0.2,
}


def set_nature_style():
    """Apply Nature-style rcParams globally."""
    plt.rcParams.update(NATURE_RC)
    sns.set_style('ticks')


# ============================================================================
# Figure sizing (in inches)
# ============================================================================

FIG_WIDTH_SINGLE = 3.5  # ~89mm
FIG_WIDTH_DOUBLE = 7.2  # ~183mm


def fig_single(height: float = 3.0):
    return plt.figure(figsize=(FIG_WIDTH_SINGLE, height))


def fig_double(height: float = 3.0):
    return plt.figure(figsize=(FIG_WIDTH_DOUBLE, height))


# ============================================================================
# Plotting helpers
# ============================================================================

def bar_with_points(
    ax,
    data,
    x: str,
    y: str,
    hue: str,
    palette: dict | None = None,
    point_color: str = COLOR_POINTS,
    bar_width: float = 0.35,
    dodge: float = 0.2,
    capsize: float = 0.1,
    alpha_bar: float = 0.85,
    x_order: list | None = None,
    hue_order: list | None = None,
):
    """Bar plot with individual points and SEM error bars.

    Deterministic ordering is important for publication figures, so you can
    supply x_order and hue_order.
    """

    # Aggregate
    agg = data.groupby([x, hue], as_index=False).agg({y: ['mean', 'sem']})
    agg.columns = [x, hue, 'mean', 'sem']

    if hue_order is None:
        hue_levels = list(pd.unique(data[hue]))
    else:
        hue_levels = list(hue_order)

    if x_order is None:
        x_levels = list(pd.unique(data[x]))
    else:
        x_levels = list(x_order)

    n_hue = len(hue_levels)

    # Positions
    x_pos = {lvl: i for i, lvl in enumerate(x_levels)}
    offsets = {lvl: (j - (n_hue - 1) / 2) * dodge for j, lvl in enumerate(hue_levels)}

    if palette is None:
        palette = dict(zip(hue_levels, sns.color_palette('viridis', n_hue)))

    # Bars
    for hue_lvl in hue_levels:
        sub = agg[agg[hue] == hue_lvl]
        xs = [x_pos[row[x]] + offsets[hue_lvl] for _, row in sub.iterrows() if row[x] in x_pos]
        ys = [row['mean'] for _, row in sub.iterrows() if row[x] in x_pos]
        errs = [row['sem'] for _, row in sub.iterrows() if row[x] in x_pos]

        ax.bar(xs, ys, width=bar_width, color=palette.get(hue_lvl, '#333333'),
               edgecolor='black', linewidth=0.5, alpha=alpha_bar, label=hue_lvl)
        ax.errorbar(xs, ys, yerr=errs, fmt='none', color='black',
                    capsize=capsize * 10, linewidth=0.8, capthick=0.8)

    # Points
    for _, row in data.iterrows():
        if row[x] not in x_pos or row[hue] not in offsets:
            continue
        xp = x_pos[row[x]] + offsets[row[hue]]
        ax.scatter(xp, row[y], color=point_color, s=12, alpha=0.5,
                   edgecolor='white', linewidth=0.3, zorder=3)

    ax.set_xticks(range(len(x_levels)))
    ax.set_xticklabels(x_levels)
    ax.legend(title=hue.replace('_', ' ').title())


def point_plot_with_err(
    ax,
    data,
    x: str,
    y: str,
    hue: str,
    palette: dict | None = None,
    markers: list | None = None,
    capsize: float = 0.08,
    x_order: list | None = None,
    hue_order: list | None = None,
):
    """Point plot with SEM error bars.

    Uses deterministic x_order / hue_order if provided.
    """

    agg = data.groupby([x, hue], as_index=False).agg({y: ['mean', 'sem']})
    agg.columns = [x, hue, 'mean', 'sem']

    if hue_order is None:
        hue_levels = list(pd.unique(data[hue]))
    else:
        hue_levels = list(hue_order)

    if x_order is None:
        x_levels = list(pd.unique(data[x]))
    else:
        x_levels = list(x_order)

    if palette is None:
        palette = dict(zip(hue_levels, [COLORS_VOLATILITY.get(h, '#333333') for h in hue_levels]))

    if markers is None:
        markers = ['o', 's', '^', 'D'][:len(hue_levels)]

    for j, hue_lvl in enumerate(hue_levels):
        sub = agg[agg[hue] == hue_lvl].copy()
        # ensure x ordering
        sub['_x'] = sub[x].apply(lambda v: x_levels.index(v) if v in x_levels else None)
        sub = sub.dropna(subset=['_x']).sort_values('_x')

        xs = sub['_x'].astype(int).tolist()
        ys = sub['mean'].values
        errs = sub['sem'].values

        ax.errorbar(xs, ys, yerr=errs, fmt=markers[j] + '-',
                    color=palette.get(hue_lvl, '#333333'), label=hue_lvl,
                    capsize=capsize * 30, linewidth=1.2, markersize=6,
                    markeredgecolor='white', markeredgewidth=0.5)

    ax.set_xticks(range(len(x_levels)))
    ax.set_xticklabels(x_levels)
    ax.legend(title=hue.replace('_', ' ').title())


def despine_and_tighten(ax):
    sns.despine(ax=ax)
    ax.figure.tight_layout()


# pandas import used inside; keep optional for faster import
import pandas as pd
