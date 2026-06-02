r"""
Regenerate the figures embedded in lecture_notes.tex.
=====================================================

These are light matplotlib figures produced from the same rod physics as the lab
(``code/dlo.py``), so the document is self-contained and reproducible.

Run from this ``source/`` directory with the project's Python interpreter:
    python make_figs.py

Outputs land in ``source/figs/`` as ``fig_*.png``.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

# Use the lab's rod as the shared physics back-end.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from dlo import Rod, grasp_vector, split_grasp          # noqa: E402

OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

# Colour scheme matching the LaTeX notes.
ROD, SAMPLE, TARGET = "#F88A35", "#E7C649", "#67C666"
GRIP_L, GRIP_R, INK = "#56A1E8", "#34C4A5", "#1A3D6D"
DOF_LABELS = [r"$x_L$", r"$y_L$", r"$\theta_L$", r"$x_R$", r"$y_R$", r"$\theta_R$"]

plt.rcParams.update({"font.size": 11, "axes.titlecolor": INK,
                     "axes.titleweight": "bold"})


# --------------------------------------------------------------------------- #
#  shared helpers
# --------------------------------------------------------------------------- #
def finite_diff_jacobian(rod, r, n_samples=5, eps=1e-3):
    r = np.asarray(r, float); J = np.zeros((2 * n_samples, 6))
    for j in range(6):
        rp = r.copy(); rp[j] += eps; rm = r.copy(); rm[j] -= eps
        J[:, j] = (rod.shape_state(*split_grasp(rp), n_samples, warm_start=False)
                   - rod.shape_state(*split_grasp(rm), n_samples,
                                     warm_start=False)) / (2 * eps)
    return J


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {os.path.relpath(path, HERE)}")


# --------------------------------------------------------------------------- #
#  fig_setup, the control problem
# --------------------------------------------------------------------------- #
def fig_setup(rod):
    left0, right0 = [-3.0, 1.0, 0.0], [3.0, 1.0, 0.0]
    left_t, right_t = [-2.70, 1.45, 0.35], [3.05, 0.55, -0.40]
    n0 = rod.solve(left0, right0, warm_start=False); p0 = rod.sample_points(n0)
    nt = rod.solve(left_t, right_t, warm_start=False); pt = rod.sample_points(nt)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.set_aspect("equal"); ax.grid(True, color="0.9"); ax.set_axisbelow(True)
    ax.plot(nt[:, 0], nt[:, 1], "-", color=TARGET, lw=2.0, alpha=0.9,
            label="target rod")
    ax.scatter(pt[:, 0], pt[:, 1], s=55, color=TARGET, edgecolors=INK,
               linewidths=0.7, label=r"target state $s^*$", zorder=4)
    ax.plot(n0[:, 0], n0[:, 1], "-", color=ROD, lw=3.0, solid_capstyle="round",
            label="rod")
    ax.scatter(p0[:, 0], p0[:, 1], s=85, color=SAMPLE, edgecolors=INK,
               linewidths=0.8, label=r"state $s$", zorder=5)
    ax.scatter([left0[0]], [left0[1]], marker="s", s=150, color=GRIP_L,
               edgecolors=INK, zorder=6, label="left gripper")
    ax.scatter([right0[0]], [right0[1]], marker="s", s=150, color=GRIP_R,
               edgecolors=INK, zorder=6, label="right gripper")
    ax.set_xlabel("world $x$"); ax.set_ylabel("world $y$")
    # Legend above the axes, clear of both the rod and the x-axis label.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
              fontsize=8, frameon=True)
    save(fig, "fig_setup.png")


# --------------------------------------------------------------------------- #
#  fig_jacobian, the Jacobian as a heat-map of its columns
# --------------------------------------------------------------------------- #
def fig_jacobian(rod):
    r0 = grasp_vector([-3.0, 1.0, 0.0], [3.0, 1.0, 0.0])
    J = finite_diff_jacobian(rod, r0)
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    v = np.abs(J).max()
    im = ax.imshow(J, cmap="coolwarm", vmin=-v, vmax=v)
    ax.set_title(r"Interaction Jacobian $J$  (one column per gripper DoF)")
    ax.set_xticks(range(6)); ax.set_xticklabels(DOF_LABELS)
    ax.set_yticks(range(10))
    ax.set_yticklabels([rf"$\dot s_{{{i}}}$" for i in range(1, 11)], fontsize=8)
    ax.set_xlabel(r"gripper DoF  $\dot r_j$")
    for (i, j), val in np.ndenumerate(J):
        ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.5,
                color="0.15")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$\partial s_i/\partial r_j$")
    save(fig, "fig_jacobian.png")


# --------------------------------------------------------------------------- #
#  fig_control, the closed loop in action
# --------------------------------------------------------------------------- #
def fig_control(rod):
    r0 = grasp_vector([-3.0, 1.0, 0.0], [3.0, 1.0, 0.0])
    r_target = grasp_vector([-2.70, 1.45, 0.35], [3.05, 0.55, -0.40])
    s_star = rod.shape_state(*split_grasp(r_target), warm_start=False)
    J = finite_diff_jacobian(rod, r0)
    Jpinv = np.linalg.pinv(J)

    # Small gain (alpha = 0.05): many iterations, a smooth steady decay, and
    # the per-step command dr is the actual action signal we plot.
    r = r0.copy().astype(float)
    s = rod.shape_state(*split_grasp(r), warm_start=False)
    errs, actions = [np.linalg.norm(s_star - s)], []
    for _ in range(200):
        e = s_star - s
        if np.linalg.norm(e) < 0.01:
            break
        dr = 0.05 * (Jpinv @ e)
        r = r + dr
        s = rod.shape_state(*split_grasp(r), warm_start=True)
        errs.append(np.linalg.norm(s_star - s)); actions.append(dr)
    errs, actions = np.array(errs), np.array(actions)

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax[0].plot(errs, "-", color=ROD, lw=2)
    ax[0].set_title(r"shape error $\|e\|=\|s^*-s\|$ vs. iteration")
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel(r"$\|e\|$")
    ax[0].set_ylim(bottom=0); ax[0].grid(True, color="0.9")
    colors = [GRIP_L, GRIP_L, GRIP_L, GRIP_R, GRIP_R, GRIP_R]
    styles = ["-", "--", ":", "-", "--", ":"]
    for j in range(6):
        ax[1].plot(actions[:, j], styles[j], color=colors[j], lw=1.6,
                   label=DOF_LABELS[j])
    ax[1].axhline(0, color="0.6", lw=0.8)
    ax[1].set_title(r"commanded action $\Delta r_j$ per iteration")
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel(r"$\Delta r_j$")
    ax[1].grid(True, color="0.9"); ax[1].legend(ncol=2, fontsize=8)
    save(fig, "fig_control.png")


# --------------------------------------------------------------------------- #
#  fig_taut, controllability singularity
# --------------------------------------------------------------------------- #
def fig_taut(rod):
    separations = np.linspace(6.0, 7.2, 18)
    smin, w, kappa = [], [], []
    for sep in separations:
        S = np.linalg.svd(finite_diff_jacobian(
            rod, np.array([-sep / 2, 1.0, 0.0, sep / 2, 1.0, 0.0])),
            compute_uv=False)
        smin.append(S[-1]); w.append(np.prod(S)); kappa.append(S[0] / S[-1])
    smin, w, kappa = map(np.array, (smin, w, kappa))

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(separations, smin, "-o", color=GRIP_L, ms=4, label=r"$\sigma_{\min}(J)$")
    ax.plot(separations, w, "-s", color=ROD, ms=4, label=r"manipulability $w$")
    ax.set_xlabel("gripper separation"); ax.set_ylabel(r"$\sigma_{\min}$,  $w$")
    ax.grid(True, color="0.9"); ax.set_axisbelow(True)
    axk = ax.twinx()
    axk.plot(separations, kappa, "--", color="0.45", label=r"$\kappa$")
    axk.set_ylabel(r"condition number $\kappa$", color="0.45")
    ax.set_title(r"Taut state: $\sigma_{\min}, w \to 0$ and $\kappa \to \infty$")
    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = axk.get_legend_handles_labels()
    ax.legend(l1 + l2, lab1 + lab2, loc="upper right", fontsize=9)
    save(fig, "fig_taut.png")


# --------------------------------------------------------------------------- #
#  fig_observability, a blind symmetric feature
# --------------------------------------------------------------------------- #
def fig_observability():
    rod = Rod(gravity=0.0)                  # exact symmetry
    s0 = rod.shape_state([-3.0, 1.0, 0.0], [3.0, 1.0, 0.0], warm_start=False)
    deltas = np.linspace(0.0, 0.8, 18)
    full, feat = [], []
    for d in deltas:
        s = rod.shape_state([-3.0, 1.0 + d, 0.0], [3.0, 1.0 - d, 0.0],
                            warm_start=False)
        full.append(np.linalg.norm(s - s0)); feat.append(abs(s[5] - s0[5]))

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(deltas, full, "-o", color=ROD, ms=4,
            label=r"full state $\|\Delta s\|$ (10-D point coords)")
    ax.plot(deltas, feat, "-s", color=GRIP_L, ms=4,
            label="midpoint-height feature (scalar)")
    ax.set_xlabel(r"antisymmetric gripper motion $\delta$")
    ax.set_ylabel(r"$|\Delta s|$"); ax.grid(True, color="0.9")
    ax.set_axisbelow(True); ax.legend(fontsize=9)
    ax.set_title("Observability: the rod deforms, a symmetric feature does not")
    save(fig, "fig_observability.png")


# --------------------------------------------------------------------------- #
#  fig_buckling, mechanical instability
# --------------------------------------------------------------------------- #
def fig_buckling(rod):
    separations = np.linspace(6.6, 4.8, 22)
    lam = np.array([rod.straight_min_eig(sep, y=1.0) for sep in separations])
    cross = int(np.argmax(lam < 0))

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(separations, lam, "-o", color=GRIP_R, ms=4)
    ax.axhline(0, color="0.6", lw=1)
    ax.plot(separations[cross], lam[cross], "o", color=ROD, ms=11,
            label=f"buckling onset (separation $\\approx$ {separations[cross]:.2f})")
    ax.invert_xaxis()
    ax.set_xlabel("gripper separation  (decreasing $\\rightarrow$ more compression)")
    ax.set_ylabel(r"$\lambda_{\min}(H_{\mathrm{energy}})$")
    ax.grid(True, color="0.9"); ax.set_axisbelow(True); ax.legend(fontsize=9)
    ax.set_title(r"Buckling: $\lambda_{\min}(H_{\mathrm{energy}})$ crosses zero")
    save(fig, "fig_buckling.png")


def main():
    rod = Rod()
    fig_setup(rod)
    fig_jacobian(rod)
    fig_control(rod)
    fig_taut(rod)
    fig_observability()
    fig_buckling(rod)
    print("done.")


if __name__ == "__main__":
    main()
