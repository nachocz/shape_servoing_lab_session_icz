"""
Shared plotting helpers for the shape-servoing lab.
===================================================

Thin wrappers around matplotlib so every exercise produces a consistent,
readable figure with the same colour scheme as the accompanying notes:

    rod      -> orange      sampled state s   -> yellow
    target   -> green       left/right grip   -> blue / teal

You are encouraged to read these helpers, but you never need to edit them.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

# Colour scheme (matches the LaTeX notes).
ROD     = "#F88A35"   # current rod
SAMPLE  = "#E7C649"   # sampled feature points (the state s)
TARGET  = "#67C666"   # target rod / target state s*
GRIP_L  = "#56A1E8"   # left gripper
GRIP_R  = "#34C4A5"   # right gripper
INK     = "#1A3D6D"   # axis text / accents


def new_axes(title: str = "", size=(6.5, 5.0)):
    """A square-ish axis with equal aspect and a light grid."""
    fig, ax = plt.subplots(figsize=size)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontweight="bold")
    return fig, ax


def draw_rod(ax, nodes, color=ROD, lw=3.0, label=None, alpha=1.0, zorder=2):
    """Draw the rod centreline from its node positions (N, 2)."""
    ax.plot(nodes[:, 0], nodes[:, 1], "-", color=color, lw=lw,
            solid_capstyle="round", label=label, alpha=alpha, zorder=zorder)


def draw_samples(ax, pts, color=SAMPLE, s=90, label=None, zorder=4):
    """Draw the sampled feature points (P, 2), the measured state."""
    ax.scatter(pts[:, 0], pts[:, 1], s=s, color=color, edgecolors=INK,
               linewidths=0.8, label=label, zorder=zorder)


def draw_grippers(ax, left_pose, right_pose, size=170, zorder=5):
    """Mark the two gripper positions (the clamped rod ends)."""
    ax.scatter([left_pose[0]], [left_pose[1]], marker="s", s=size,
               color=GRIP_L, edgecolors=INK, linewidths=1.0, zorder=zorder)
    ax.scatter([right_pose[0]], [right_pose[1]], marker="s", s=size,
               color=GRIP_R, edgecolors=INK, linewidths=1.0, zorder=zorder)


def legend_below(ax, ncol=3, fontsize=8):
    """Place the legend in a strip *under* the axes so it never overlaps data."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=ncol,
              fontsize=fontsize, frameon=True, borderaxespad=0.0)


def draw_matrix(ax, mat, title=None, xticklabels=None, cmap="coolwarm",
                vmax=None, fmt="{:.1f}", fontsize=6.5):
    """Render a matrix as an annotated heat-map (one cell per entry)."""
    mat = np.asarray(mat, float)
    vmax = vmax if vmax is not None else (np.abs(mat).max() or 1.0)
    ax.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="equal")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, fmt.format(v), ha="center", va="center",
                fontsize=fontsize, color="0.12")
    ax.set_yticks([])
    if xticklabels is not None:
        ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels(xticklabels,
                                                               fontsize=8)
    else:
        ax.set_xticks([])
    if title:
        ax.set_title(title, color=INK, fontsize=10, fontweight="bold")
    ax.set_anchor("N")


def draw_colvec(ax, v, title=None, cmap="coolwarm", vmax=None, fmt="{:.2f}",
                fontsize=7):
    """Render a vector as a single annotated column (the ds = J dr picture)."""
    v = np.asarray(v, float).reshape(-1, 1)
    vmax = vmax if vmax is not None else (np.abs(v).max() or 1.0)
    ax.imshow(v, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="equal")
    for i, val in enumerate(v[:, 0]):
        ax.text(0, i, fmt.format(val), ha="center", va="center",
                fontsize=fontsize, color="0.12")
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, color=INK, fontsize=10, fontweight="bold")
    ax.set_anchor("N")


def op_label(ax, symbol):
    """A bare operator (=, *, ...) used as a spacer between matrix/vector axes."""
    ax.axis("off")
    ax.text(0.5, 0.5, symbol, ha="center", va="center", fontsize=20,
            color=INK, transform=ax.transAxes)


def finish(fig, save_as: str | None = None, show: bool = True, tight: bool = True):
    """Tidy layout, optionally save to disk, and optionally display.

    ``show`` is silently skipped on non-interactive ("Agg") backends so the
    scripts also run cleanly headless. Pass ``tight=False`` for hand-laid-out
    gridspec figures where ``tight_layout`` would fight the manual spacing.
    """
    if tight:
        fig.tight_layout()
    if save_as:
        fig.savefig(save_as, dpi=130, bbox_inches="tight")
        print(f"[saved] {save_as}")
    if show and not plt.get_backend().lower().endswith("agg"):
        plt.show()
    plt.close(fig)
