"""
Exercise 3: The interaction Jacobian and its inverse
======================================================
Companion to section "The Jacobian model" of the notes.

Goal of this exercise
---------------------
Build the local linear map  ds = J dr  between gripper motion and shape change,
characterise its rank and conditioning from the singular values, and close the
control loop with the pseudo-inverse step  dr = alpha * J^+ (s* - s).

Three sub-tasks:
    (A) estimate J by finite differences (move each of the 6 DoF a little),
    (B) analyse J with the SVD: rank, manipulability w, condition number kappa,
    (C) bring the measured shape to a target using J^+, and observe the error decrease.

In this exercise J is recomputed once and held fixed, a constant local model.
Exercise 4 will *learn* and *update* it from data instead.

What you have to do is marked with TODO. Run when finished:
    python ex3_jacobian_incomplete.py
"""
import numpy as np
import matplotlib.pyplot as plt

from dlo import Rod, grasp_vector, split_grasp
import labviz as viz

DOF_LABELS = ["xL", "yL", "thL", "xR", "yR", "thR"]


# --------------------------------------------------------------------------- #
#  (A) the interaction Jacobian by finite differences
# --------------------------------------------------------------------------- #
def finite_diff_jacobian(rod, r, n_samples=5, eps=1e-3):
    """Central-difference Jacobian J = ds/dr at the grasp r, shape (2P, 6)."""
    r = np.asarray(r, float)
    m = 2 * n_samples
    J = np.zeros((m, 6))
    for j in range(6):                       # one column per gripper DoF
        rp = r.copy(); rp[j] += eps
        rm = r.copy(); rm[j] -= eps
        # TODO (A): measure the shape at r+eps and r-eps along DoF j and fill
        #           column j with the central difference (s_plus - s_minus)/(2 eps).
        #           Hint: rod.shape_state(*split_grasp(rr), n_samples, warm_start=False)
        s_plus  = ...
        s_minus = ...
        J[:, j] = ...
    return J


# --------------------------------------------------------------------------- #
#  (B) SVD rank and conditioning metrics
# --------------------------------------------------------------------------- #
def svd_metrics(J, tol=1e-3):
    """Singular values and the derived rank / manipulability / conditioning."""
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    rank = int(np.sum(S > tol * S[0]))
    # TODO (B): manipulability w is the product of all singular values;
    #           condition number kappa is sigma_max / sigma_min.
    manip = ...
    cond = ...
    return S, rank, manip, cond


# --------------------------------------------------------------------------- #
#  (C) closed-loop control with the pseudo-inverse
# --------------------------------------------------------------------------- #
def control_loop(rod, J, r_start, s_star, gain=0.05,
                 tol=0.01, max_iters=200, n_samples=5):
    """Iterate dr = gain * J^+ (s* - s) until the shape error is small.

    The gain is deliberately small (alpha = 0.05): each step is a gentle
    fraction of the full least-squares correction, so the loop takes many
    iterations and the error decreases smoothly and steadily towards zero. We
    return the per-iteration action dr.
    """
    # TODO (C1): build the left pseudo-inverse of the tall J: (J^T J)^{-1} J^T.
    #            (You may also use np.linalg.pinv(J).)
    Jpinv = ...

    r = np.asarray(r_start, float).copy()
    s = rod.shape_state(*split_grasp(r), n_samples, warm_start=False)
    hist, actions = [np.linalg.norm(s_star - s)], []
    for _ in range(max_iters):
        e = s_star - s
        if np.linalg.norm(e) < tol:
            break
        # TODO (C2): the pseudo-inverse control step (the action commanded now).
        dr = ...
        r = r + dr
        s = rod.shape_state(*split_grasp(r), n_samples, warm_start=True)
        hist.append(np.linalg.norm(s_star - s))
        actions.append(dr)
    return r, np.array(hist), np.array(actions)


def main():
    rod = Rod()
    r0 = grasp_vector([-3.0, 1.0, 0.0], [3.0, 1.0, 0.0])
    r_target = grasp_vector([-2.70, 1.45, 0.35], [3.05, 0.55, -0.40])
    s_star = rod.shape_state(*split_grasp(r_target), warm_start=False)

    J = finite_diff_jacobian(rod, r0)
    print(f"J has shape {J.shape}  (10 shape features x 6 gripper DoF)")

    S, rank, w, kappa = svd_metrics(J)
    print(f"singular values: {np.round(S, 3)}")
    print(f"rank = {rank}/6     manipulability w = {w:.3f}     "
          f"condition number kappa = {kappa:.1f}")

    r_end, hist, actions = control_loop(rod, J, r0, s_star)
    print(f"shape error ||e||: {hist[0]:.3f} -> {hist[-1]:.3f}  "
          f"in {len(hist) - 1} iterations  (gain alpha = 0.05)")

    # ----- figure: J heat-map, singular values | error, actions -------------
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    im = ax[0, 0].imshow(J, cmap="coolwarm", vmin=-np.abs(J).max(),
                         vmax=np.abs(J).max())
    ax[0, 0].set_title("Jacobian J  (column = one DoF)", color=viz.INK,
                       fontweight="bold")
    ax[0, 0].set_xticks(range(6)); ax[0, 0].set_xticklabels(DOF_LABELS, fontsize=8)
    ax[0, 0].set_ylabel("shape feature index")
    fig.colorbar(im, ax=ax[0, 0], fraction=0.046, pad=0.04)

    ax[0, 1].bar(range(1, len(S) + 1), S, color=viz.GRIP_L, edgecolor=viz.INK)
    ax[0, 1].set_title(rf"singular values   $\kappa$ = {kappa:.1f}",
                       color=viz.INK, fontweight="bold")
    ax[0, 1].set_xlabel("channel i"); ax[0, 1].set_ylabel(r"$\sigma_i$")
    ax[0, 1].grid(True, axis="y", color="0.9"); ax[0, 1].set_axisbelow(True)

    ax[1, 0].plot(hist, "-", color=viz.ROD, lw=2)
    ax[1, 0].set_title("shape error vs. iteration", color=viz.INK,
                       fontweight="bold")
    ax[1, 0].set_xlabel("iteration")
    ax[1, 0].set_ylabel(r"$\|s^* - s\|$")
    ax[1, 0].set_ylim(bottom=0)
    ax[1, 0].grid(True, color="0.9")

    colors = [viz.GRIP_L] * 3 + [viz.GRIP_R] * 3
    styles = ["-", "--", ":"] * 2
    for j in range(6):
        ax[1, 1].plot(actions[:, j], styles[j], color=colors[j], lw=1.6,
                      label=DOF_LABELS[j])
    ax[1, 1].axhline(0, color="0.6", lw=0.8)
    ax[1, 1].set_title(r"commanded action $\Delta r$ per iteration",
                       color=viz.INK, fontweight="bold")
    ax[1, 1].set_xlabel("iteration"); ax[1, 1].set_ylabel(r"$\Delta r_j$")
    ax[1, 1].grid(True, color="0.9"); ax[1, 1].legend(ncol=2, fontsize=8)
    viz.finish(fig, save_as="ex3_jacobian.png")


if __name__ == "__main__":
    main()
