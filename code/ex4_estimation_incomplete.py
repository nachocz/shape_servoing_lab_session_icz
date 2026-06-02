"""
Exercise 4: Estimating and updating the Jacobian
==================================================
Companion to section "Estimating J" of the notes.

Goal of this exercise
---------------------
In practice we never know the true Jacobian J, it hides the rod mechanics.
We *estimate* it, and we write the estimate J_hat:

    (A) OFFLINE: move each gripper DoF a little, collect the input/output pairs
        into data matrices dR (6 x K) and dS (10 x K), and fit
            J_hat = dS dR^+   (least-squares fit of dS = J_hat dR).

    (B) ONLINE: the offline J_hat is only accurate near the starting grasp.
        As the rod deforms, refresh it after every control step with the
        Broyden rank-1 update
            J_hat <- J_hat + (ds - J_hat dr) dr^T / (dr^T dr).

We then run the SAME controller twice on a large target: once with the offline
J_hat held fixed, once with Broyden updates. Both reach the target, but updating
J_hat online makes the loop converge several times faster.

What you have to do is marked with TODO. Run when finished:
    python ex4_estimation_incomplete.py
"""
import numpy as np
import matplotlib.pyplot as plt

from dlo import Rod, grasp_vector, split_grasp
import labviz as viz

DOF_LABELS = ["xL", "yL", "thL", "xR", "yR", "thR"]
CAL_AMP = np.array([0.35, 0.35, 0.18, 0.35, 0.35, 0.18])   # per-DoF amplitude
CAL_FRACS = (-1.0, -0.5, 0.5, 1.0)


# --------------------------------------------------------------------------- #
#  (A) offline estimation by least-squares regression
# --------------------------------------------------------------------------- #
def offline_jacobian(rod, r0, n_samples=5):
    """Apply small calibration motions to each DoF, then regress
    J_hat = dS dR^+ from the gathered data."""
    r0 = np.asarray(r0, float)
    s0 = rod.shape_state(*split_grasp(r0), n_samples, warm_start=False)
    dR_cols, dS_cols = [], []
    for dof in range(6):
        for frac in CAL_FRACS:
            r = r0.copy(); r[dof] += frac * CAL_AMP[dof]
            s = rod.shape_state(*split_grasp(r), n_samples, warm_start=True)
            dR_cols.append(r - r0)
            dS_cols.append(s - s0)
    dR = np.column_stack(dR_cols)            # (6, K)
    dS = np.column_stack(dS_cols)            # (2M, K)
    # TODO (A): least-squares fit of  dS = J_hat dR.  Use the pseudo-inverse:
    #           J_hat = dS @ pinv(dR).
    J_hat = ...
    return J_hat, dR, dS


# --------------------------------------------------------------------------- #
#  (B) online Broyden rank-1 update
# --------------------------------------------------------------------------- #
def broyden_update(J_hat, dr, ds):
    """Correct J_hat using the latest (dr, ds) so that it predicts ds better."""
    # TODO (B): implement  J_hat + (ds - J_hat dr) dr^T / (dr^T dr).
    #           Hint: np.outer(...) builds the rank-1 correction matrix.
    return ...


# --------------------------------------------------------------------------- #
#  shared control loop, with Broyden updates optionally switched on
# --------------------------------------------------------------------------- #
def control_loop(rod, J_hat, r0, s_star, use_broyden, gain=0.05,
                 tol=0.01, max_iters=450, n_samples=5):
    """Run shape servoing with the estimate J_hat, optionally Broyden-updated.

    The small gain alpha = 0.05 yields many iterations and a finely resolved
    error curve. We record, for every step, the commanded action dr, the
    measured shape change ds, and the estimate J_hat used, so the relation
    ds ≈ J_hat dr can be visualised directly.
    """
    Jh = J_hat.copy()
    r = np.asarray(r0, float).copy()
    s = rod.shape_state(*split_grasp(r), n_samples, warm_start=False)
    hist, actions, dss, Jsnap = [np.linalg.norm(s_star - s)], [], [], []
    for _ in range(max_iters):
        e = s_star - s
        if np.linalg.norm(e) < tol:
            break
        dr = gain * (np.linalg.pinv(Jh) @ e)        # action commanded this step
        s_prev = s.copy()
        r = r + dr
        s = rod.shape_state(*split_grasp(r), n_samples, warm_start=True)
        ds = s - s_prev                              # measured shape change
        Jsnap.append(Jh.copy()); actions.append(dr); dss.append(ds)
        if use_broyden:
            Jh = broyden_update(Jh, dr, ds)
        hist.append(np.linalg.norm(s_star - s))
    return dict(hist=np.array(hist), actions=np.array(actions),
                dss=np.array(dss), Jsnap=Jsnap)


def finite_diff_jacobian(rod, r, n_samples=5, eps=1e-3):
    """The 'true' Jacobian (for comparison only)."""
    r = np.asarray(r, float); J = np.zeros((2 * n_samples, 6))
    for j in range(6):
        rp = r.copy(); rp[j] += eps; rm = r.copy(); rm[j] -= eps
        J[:, j] = (rod.shape_state(*split_grasp(rp), n_samples, warm_start=False)
                   - rod.shape_state(*split_grasp(rm), n_samples,
                                     warm_start=False)) / (2 * eps)
    return J


def main():
    rod = Rod()
    r0 = grasp_vector([-3.0, 1.0, 0.0], [3.0, 1.0, 0.0])
    # A large target, far enough that the offline estimate, taken at r0, is a
    # poor local model by the time the rod has deformed this much.
    r_target = grasp_vector([-3.5, 1.5, 0.5], [3.5, 0.5, -0.5])
    s_star = rod.shape_state(*split_grasp(r_target), warm_start=False)

    J_hat, dR, dS = offline_jacobian(rod, r0)
    J_true = finite_diff_jacobian(rod, r0)
    print(f"offline fit residual ||dS - J_hat dR||_F = "
          f"{np.linalg.norm(dS - J_hat @ dR):.3f}")
    print(f"offline estimate error ||J_hat - J_true||_F = "
          f"{np.linalg.norm(J_hat - J_true):.3f}")

    rec_static  = control_loop(rod, J_hat, r0, s_star, use_broyden=False)
    rec_broyden = control_loop(rod, J_hat, r0, s_star, use_broyden=True)
    hist_static, hist_broyden = rec_static["hist"], rec_broyden["hist"]
    print(f"fixed   J_hat:  {hist_static[0]:.2f} -> {hist_static[-1]:.3f}  "
          f"in {len(hist_static) - 1} iters  (slow)")
    print(f"Broyden J_hat:  {hist_broyden[0]:.2f} -> {hist_broyden[-1]:.3f}  "
          f"in {len(hist_broyden) - 1} iters  (~3x faster, gain alpha = 0.05)")

    # A representative online step, to display the relation ds ≈ J_hat dr.
    k = min(5, len(rec_broyden["actions"]) - 1)
    Jk, drk, dsk = rec_broyden["Jsnap"][k], rec_broyden["actions"][k], \
        rec_broyden["dss"][k]

    # ----- figure --------------------------------------------------------------
    #   top:    the column-vector relation   ds  ≈  J_hat · dr
    #   bottom: convergence and the commanded action per iteration
    fig = plt.figure(figsize=(12, 8.8))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.95], hspace=0.42)

    top = outer[0].subgridspec(1, 5, width_ratios=[1, 0.6, 6, 0.6, 1], wspace=0.12)
    axDs = fig.add_subplot(top[0, 0]); axEq = fig.add_subplot(top[0, 1])
    axJ  = fig.add_subplot(top[0, 2]); axDot = fig.add_subplot(top[0, 3])
    axDr = fig.add_subplot(top[0, 4])
    viz.draw_colvec(axDs, dsk, title=r"$\Delta s$  (measured, $\mathbb{R}^{10}$)")
    viz.op_label(axEq, r"$\approx$")
    viz.draw_matrix(axJ, Jk, title=r"$\hat J$  (current estimate, $10\times 6$)")
    viz.op_label(axDot, r"$\cdot$")
    viz.draw_colvec(axDr, drk, title=r"$\Delta r$  (action, $\mathbb{R}^{6}$)")
    fig.text(0.5, 0.52,
             r"One online step: measured $\Delta s$, current estimate $\hat J$, and "
             r"commanded action $\Delta r$ obey $\Delta s \approx \hat J\,\Delta r$; "
             r"the residual $\Delta s - \hat J\,\Delta r$ feeds the Broyden update.",
             ha="center", fontsize=9, color=viz.INK, style="italic")

    bot = outer[1].subgridspec(1, 2, wspace=0.3)
    axConv = fig.add_subplot(bot[0, 0]); axAct = fig.add_subplot(bot[0, 1])

    axConv.plot(hist_static, "-", color="0.5", lw=2, label="offline, no update")
    axConv.plot(hist_broyden, "-", color=viz.ROD, lw=2, label="Broyden update")
    axConv.set_title("fixed vs. updated estimate", color=viz.INK,
                     fontweight="bold")
    axConv.set_xlabel("iteration"); axConv.set_ylabel(r"$\|s^* - s\|$")
    axConv.set_ylim(bottom=0)
    axConv.grid(True, color="0.9"); axConv.legend()

    acts = rec_broyden["actions"]
    colors = [viz.GRIP_L] * 3 + [viz.GRIP_R] * 3
    styles = ["-", "--", ":"] * 2
    for j in range(6):
        axAct.plot(acts[:, j], styles[j], color=colors[j], lw=1.5,
                   label=DOF_LABELS[j])
    axAct.axhline(0, color="0.6", lw=0.8)
    axAct.set_title(r"commanded action $\Delta r$ per iteration (Broyden)",
                    color=viz.INK, fontweight="bold")
    axAct.set_xlabel("iteration"); axAct.set_ylabel(r"$\Delta r_j$")
    axAct.grid(True, color="0.9"); axAct.legend(ncol=2, fontsize=8)
    viz.finish(fig, save_as="ex4_estimation.png", tight=False)


if __name__ == "__main__":
    main()
