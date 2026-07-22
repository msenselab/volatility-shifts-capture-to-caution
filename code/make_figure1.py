"""Generate Figure 1 for the volatility-in-suppression manuscript.

The figure is scripted so the search display is reproducible: the display is
square, rings are circular, and item notches are placed deterministically.

Usage:
    uv run python code/make_figure1.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


BLUE = "#2F6FD6"
PRESENT = "#2F6FD6"
ABSENT = "#F2F2F2"
GRAY = "#9A9A9A"
TEXT = "#111111"


def rotated_points(cx: float, cy: float, width: float, height: float, angle_deg: float) -> np.ndarray:
    """Rectangle corners rotated around center."""
    angle = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    local = np.array(
        [
            [-width / 2, -height / 2],
            [width / 2, -height / 2],
            [width / 2, height / 2],
            [-width / 2, height / 2],
        ]
    )
    return local @ rot.T + np.array([cx, cy])


def local_to_world(cx: float, cy: float, x: float, y: float, angle_deg: float) -> tuple[float, float]:
    angle = np.deg2rad(angle_deg)
    wx = cx + x * np.cos(angle) - y * np.sin(angle)
    wy = cy + x * np.sin(angle) + y * np.cos(angle)
    return wx, wy


def draw_bar(
    ax,
    x: float,
    y: float,
    *,
    angle: float = 0,
    notch_top: bool = True,
    color: str = GRAY,
    edge: str = "#777777",
    width: float = 0.08,
    height: float = 0.42,
    notch_count: int = 1,
) -> None:
    """Draw one search item with one notch, or two for the response-neutral distractor."""
    pts = rotated_points(x, y, width, height, angle)
    ax.fill(pts[:, 0], pts[:, 1], color=color, ec=edge, lw=0.25, zorder=3)
    notch_positions = [height * (0.36 if notch_top else -0.36)]
    if notch_count == 2:
        notch_positions = [height * 0.36, -height * 0.36]
    for notch_y in notch_positions:
        nx, ny = local_to_world(x, y, 0, notch_y, angle)
        ax.add_patch(Circle((nx, ny), 0.024, fc="black", ec="black", lw=0, zorder=4))


def draw_panel_a(ax) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(-3.0, 3.0)
    ax.axis("off")

    # Square search display.
    ax.add_patch(Rectangle((-2.75, -2.75), 5.5, 5.5, fc="black", ec="black", lw=0.8, zorder=0))

    for r in [0.75, 1.35, 1.85, 2.35]:
        ax.add_patch(Circle((0, 0), r, fill=False, ec="#6F6F6F", lw=0.55, ls=(0, (1.2, 2.0)), zorder=1))

    ax.plot([-0.12, 0.12], [0, 0], color="white", lw=1.0, zorder=5)
    ax.plot([0, 0], [-0.12, 0.12], color="white", lw=1.0, zorder=5)

    second_ring_angles = np.array([22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5])
    for a in second_ring_angles:
        x, y = 1.35 * np.cos(np.deg2rad(a)), 1.35 * np.sin(np.deg2rad(a))
        ax.add_patch(Circle((x, y), 0.30, fill=False, ec="white", lw=0.8, ls=(0, (4, 2)), zorder=2))

    # 40 item positions across four rings: 8 + 8 + 12 + 12.
    rings = [
        (0.75, np.linspace(0, 315, 8)),
        (1.35, second_ring_angles),
        (1.85, np.linspace(15, 345, 12)),
        (2.35, np.linspace(0, 330, 12)),
    ]
    target_angle = 112.5
    distractor_angle = 67.5
    notch_pattern = {}
    idx = 0
    for radius, angles in rings:
        for a in angles:
            idx += 1
            notch_pattern[(round(radius, 2), round(float(a), 1))] = idx % 2 == 0

    for radius, angles in rings:
        for a in angles:
            x, y = radius * np.cos(np.deg2rad(a)), radius * np.sin(np.deg2rad(a))
            if np.isclose(radius, 1.35) and np.isclose(a, target_angle):
                # rotated_points rotates counter-clockwise, so a right-tilted bar
                # (top leaning right, as described in the text) needs a negative angle.
                draw_bar(ax, x, y, angle=-12, notch_top=True, color="#D0D0D0", edge="#B8B8B8", width=0.09, height=0.46)
            elif np.isclose(radius, 1.35) and np.isclose(a, distractor_angle):
                draw_bar(
                    ax,
                    x,
                    y,
                    angle=45,
                    notch_top=False,
                    color="#D0D0D0",
                    edge="#B8B8B8",
                    width=0.09,
                    height=0.46,
                    notch_count=2,
                )
            else:
                draw_bar(
                    ax,
                    x,
                    y,
                    angle=0,
                    notch_top=notch_pattern[(round(radius, 2), round(float(a), 1))],
                    color=GRAY,
                    edge="#777777",
                )


def add_callout(
    fig,
    ax_from,
    xy_data,
    text_xy_fig,
    label,
    *,
    color=TEXT,
    arrow_color=BLUE,
    ha="left",
    anchor_offset=0.085,
) -> None:
    xy_fig = fig.transFigure.inverted().transform(ax_from.transData.transform(xy_data))
    fig.text(text_xy_fig[0], text_xy_fig[1], label, ha=ha, va="center", color=color, fontsize=8)
    if ha == "left":
        x_anchor = text_xy_fig[0] + anchor_offset
    else:
        x_anchor = text_xy_fig[0] - anchor_offset
    arrow = FancyArrowPatch(
        posA=(x_anchor, text_xy_fig[1]),
        posB=xy_fig,
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=8,
        lw=0.8,
        color=arrow_color,
    )
    fig.add_artist(arrow)


def draw_markov(ax, pp: float, pa: float, ap: float, aa: float) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    present = (0.28, 0.62)
    absent = (0.72, 0.62)
    node_r = 0.105
    ax.add_patch(Circle(present, node_r, fc="#DCEBFF", ec=BLUE, lw=0.9))
    ax.add_patch(Circle(absent, node_r, fc="#F0F0F0", ec="#9A9A9A", lw=0.9))
    ax.text(*present, "Present", ha="center", va="center", fontsize=8)
    ax.text(*absent, "Absent", ha="center", va="center", fontsize=8)

    arrow_kw = dict(arrowstyle="-|>", mutation_scale=8, lw=0.8, color="black")
    ax.add_patch(FancyArrowPatch((0.39, 0.66), (0.61, 0.66), connectionstyle="arc3,rad=0", **arrow_kw))
    ax.add_patch(FancyArrowPatch((0.61, 0.58), (0.39, 0.58), connectionstyle="arc3,rad=0", **arrow_kw))
    ax.text(0.50, 0.72, f"{pa:.2f}".replace("0.", "."), ha="center", va="bottom", fontsize=8)
    ax.text(0.50, 0.50, f"{ap:.2f}".replace("0.", "."), ha="center", va="top", fontsize=8)

    ax.add_patch(FancyArrowPatch((0.22, 0.72), (0.20, 0.56), connectionstyle="arc3,rad=1.5", **arrow_kw))
    ax.add_patch(FancyArrowPatch((0.78, 0.72), (0.80, 0.56), connectionstyle="arc3,rad=-1.5", **arrow_kw))
    ax.text(0.15, 0.78, f"{pp:.2f}".replace("0.", "."), ha="center", va="center", fontsize=8)
    ax.text(0.85, 0.78, f"{aa:.2f}".replace("0.", "."), ha="center", va="center", fontsize=8)


def draw_sequence(ax, sequence: list[int]) -> None:
    ax.set_xlim(0, len(sequence))
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(len(sequence) / 2, 0.96, "Example trial sequence", ha="center", va="top", fontsize=8, fontweight="bold")
    y = 0.43
    for i, present in enumerate(sequence):
        fc = PRESENT if present else ABSENT
        ax.add_patch(Rectangle((i + 0.08, y), 0.72, 0.22, fc=fc, ec="black", lw=0.45))
        if present:
            # Schematic response-neutral distractor, with two notches, inside present cells.
            cx, cy = i + 0.44, y + 0.11
            pts = rotated_points(cx, cy, 0.09, 0.17, 18)
            ax.fill(pts[:, 0], pts[:, 1], color="white", ec="white", lw=0.2, zorder=2)
            for notch_y in (0.055, -0.055):
                nx, ny = local_to_world(cx, cy, 0, notch_y, 18)
                ax.add_patch(Circle((nx, ny), 0.011, fc="black", ec="black", lw=0, zorder=3))
    ax.text(0.08, 0.16, "Trial 1", ha="left", va="center", fontsize=7)
    ax.text(len(sequence) - 0.08, 0.16, f"Trial {len(sequence)}", ha="right", va="center", fontsize=7)


def draw_legend(fig) -> None:
    x0, y0 = 0.34, 0.075
    w, h = 0.018, 0.025
    for x, fc, label in [(x0, PRESENT, "Distractor present"), (x0 + 0.22, ABSENT, "Distractor absent")]:
        fig.add_artist(Rectangle((x, y0), w, h, transform=fig.transFigure, fc=fc, ec="black", lw=0.45))
        if fc == PRESENT:
            ax_dummy = fig.add_axes([x, y0, w, h], frameon=False)
            ax_dummy.set_xlim(0, 1)
            ax_dummy.set_ylim(0, 1)
            ax_dummy.axis("off")
            pts = rotated_points(0.5, 0.5, 0.16, 0.52, 18)
            ax_dummy.fill(pts[:, 0], pts[:, 1], color="white", ec="white", lw=0.2)
            for notch_y in (0.17, -0.17):
                nx, ny = local_to_world(0.5, 0.5, 0, notch_y, 18)
                ax_dummy.add_patch(Circle((nx, ny), 0.036, fc="black", ec="black", lw=0))
        fig.text(x + w + 0.008, y0 + h / 2, f"= {label}", ha="left", va="center", fontsize=8)
    fig.text(0.5, 0.035, "Overall distractor prevalence = 50% in both sessions", ha="center", va="center", fontsize=8)


def main() -> None:
    fig = plt.figure(figsize=(7.2, 5.1), dpi=300)
    fig.patch.set_facecolor("white")

    fig.text(0.035, 0.94, "A", fontsize=15, fontweight="bold", ha="left", va="top")
    fig.text(0.075, 0.94, "Search display", fontsize=12, fontweight="bold", ha="left", va="top")
    ax_a = fig.add_axes([0.36, 0.58, 0.28, 0.36])
    draw_panel_a(ax_a)

    # Target and distractor positions on the second ring.
    target_xy = (1.35 * np.cos(np.deg2rad(112.5)), 1.35 * np.sin(np.deg2rad(112.5)))
    dist_xy = (1.35 * np.cos(np.deg2rad(67.5)), 1.35 * np.sin(np.deg2rad(67.5)))
    add_callout(fig, ax_a, target_xy, (0.17, 0.78), "Target:\n12° right-tilted bar", arrow_color=BLUE, anchor_offset=0.085)
    add_callout(
        fig,
        ax_a,
        dist_xy,
        (0.78, 0.78),
        "Distractor:\n45° left-tilted bar",
        arrow_color=BLUE,
        ha="right",
        anchor_offset=0.085,
    )
    add_callout(
        fig,
        ax_a,
        (1.35 * np.cos(np.deg2rad(157.5)), 1.35 * np.sin(np.deg2rad(157.5))),
        (0.17, 0.62),
        "8 possible\ntarget/distractor\nlocations",
        arrow_color="#888888",
        anchor_offset=0.10,
    )

    fig.add_artist(plt.Line2D([0.03, 0.97], [0.53, 0.53], transform=fig.transFigure, color="#555555", lw=0.6))
    fig.text(0.035, 0.505, "B", fontsize=15, fontweight="bold", ha="left", va="top")
    fig.text(0.075, 0.505, "Volatility manipulation", fontsize=12, fontweight="bold", ha="left", va="top")
    fig.add_artist(plt.Line2D([0.5, 0.5], [0.15, 0.48], transform=fig.transFigure, color="#9A9A9A", lw=0.6, ls="--"))

    ax_h = fig.add_axes([0.08, 0.30, 0.36, 0.18])
    ax_l = fig.add_axes([0.56, 0.30, 0.36, 0.18])
    draw_markov(ax_h, pp=0.30, pa=0.70, ap=0.70, aa=0.30)
    draw_markov(ax_l, pp=0.70, pa=0.30, ap=0.30, aa=0.70)

    high_seq = [1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0]
    low_seq = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0]
    ax_hs = fig.add_axes([0.08, 0.16, 0.36, 0.14])
    ax_ls = fig.add_axes([0.56, 0.16, 0.36, 0.14])
    draw_sequence(ax_hs, high_seq)
    draw_sequence(ax_ls, low_seq)
    fig.text(0.26, 0.128, "High volatility", ha="center", va="center", color="#1F5FBF", fontsize=10, fontweight="bold")
    fig.text(0.74, 0.128, "Low volatility", ha="center", va="center", color="#1F5FBF", fontsize=10, fontweight="bold")
    draw_legend(fig)

    fig.savefig(FIG_DIR / "figure1.png", dpi=600)
    fig.savefig(FIG_DIR / "figure1.pdf")
    fig.savefig(FIG_DIR / "figure1.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
