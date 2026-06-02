"""
Exercise 5: The three ways the loop fails
===========================================
Companion to section "Three ways the loop fails" of the notes.

Goal of this exercise
---------------------
Reproduce, with the same rod and Jacobian tools as before, each of the three
singularities, and see its numerical signature directly.

    (1) CONTROLLABILITY (taut state). Pull the rod straight by increasing the
        separation between the grippers. The columns of J collapse:
        sigma_min -> 0, w -> 0, kappa -> infinity. J^+ would then amplify
        commands without bound.

    (2) OBSERVABILITY (insensitive feature). Move one gripper up while the other
        moves down by the same amount. The rod clearly deforms (the full state
        moves a lot), but a symmetric scalar feature (the midpoint height)
        stays put. That feature is insensitive to the deformation.

    (3) MECHANICAL INSTABILITY (buckling). Compress the rod by reducing the
        gripper separation. The smallest eigenvalue of the elastic-energy
        Hessian crosses zero: the straight equilibrium becomes unstable and the
        rod snaps.

What you have to do is marked with TODO. Run when finished:
    python ex5_failure_modes_incomplete.py
"""
import numpy as np
import matplotlib.pyplot as plt

from dlo import Rod, split_grasp
import labviz as viz


def finite_diff_jacobian(rod, r, n_samples=5, eps=1e-3):
    r = np.asarray(r, float); J = np.zeros((2 * n_samples, 6))
    for j in range(6):
        rp = r.copy(); rp[j] += eps; rm = r.copy(); rm[j] -= eps
        J[:, j] = (rod.shape_state(*split_grasp(rp), n_samples, warm_start=False)
                   - rod.shape_state(*split_grasp(rm), n_samples,
                                     warm_start=False)) / (2 * eps)
    return J


# --------------------------------------------------------------------------- #
#  (1) controllability: the taut-state curve
# --------------------------------------------------------------------------- #
def taut_curve(rod, separations):
    smin, w, kappa = [], [], []
    for sep in separations:
        r = np.array([-sep / 2, 1.0, 0.0, sep / 2, 1.0, 0.0])
        S = np.linalg.svd(finite_diff_jacobian(rod, r), compute_uv=False)
        # TODO (1): from the singular values S (sorted, descending), append
        #           sigma_min, manipulability w = product of all sigma, and
        #           condition number kappa = sigma_max / sigma_min.
        smin.append(...)
        w.append(...)
        kappa.append(...)
    return np.array(smin), np.array(w), np.array(kappa)


# --------------------------------------------------------------------------- #
#  (2) observability: a feature insensitive to an antisymmetric deformation
# --------------------------------------------------------------------------- #
def observability_curve(rod, deltas):
    s0 = rod.shape_state([-3.0, 1.0, 0.0], [3.0, 1.0, 0.0], warm_start=False)
    full, feat = [], []
    for d in deltas:
        # TODO (2): make the motion antisymmetric, left gripper y rises by d,
        #           right gripper y drops by d (x and theta unchanged).
        left  = ...
        right = ...
        s = rod.shape_state(left, right, warm_start=False)
        full.append(np.linalg.norm(s - s0))      # full-state change
        feat.append(abs(s[5] - s0[5]))            # midpoint-height change
    return np.array(full), np.array(feat)


# --------------------------------------------------------------------------- #
#  (3) mechanical instability: the buckling eigenvalue
# --------------------------------------------------------------------------- #
def buckling_curve(rod, separations):
    # TODO (3): for each separation, ask the rod for the smallest eigenvalue of
    #           the straight-configuration energy Hessian:
    #           rod.straight_min_eig(sep).
    return np.array([... for sep in separations])


def main():
    rod = Rod()
    # The observability demo uses a gravity-free rod so the symmetry is exact.
    rod_sym = Rod(gravity=0.0)

    seps_taut = np.linspace(6.0, 7.2, 18)
    smin, w, kappa = taut_curve(rod, seps_taut)

    deltas = np.linspace(0.0, 0.8, 18)
    full, feat = observability_curve(rod_sym, deltas)

    seps_buck = np.linspace(6.6, 4.8, 22)
    lam = buckling_curve(rod, seps_buck)
    cross = np.argmax(lam < 0)            # first separation where it goes unstable

    print(f"(1) taut:   sigma_min {smin[0]:.3f} -> {smin[-1]:.3f},  "
          f"kappa {kappa[0]:.0f} -> {kappa[-1]:.0f}")
    print(f"(2) observ: full-state ||ds|| up to {full[-1]:.2f}, "
          f"but midpoint feature stays <= {feat.max():.4f}")
    print(f"(3) buckle: lambda_min crosses 0 near separation {seps_buck[cross]:.2f}")

    # ----- three-panel figure -------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))

    ax[0].plot(seps_taut, smin, "-o", color=viz.GRIP_L, ms=3,
               label=r"$\sigma_{\min}$")
    ax[0].plot(seps_taut, w, "-s", color=viz.ROD, ms=3, label=r"$w$")
    ax[0].set_title("(1) Controllability: taut state", color=viz.INK,
                    fontweight="bold")
    ax[0].set_xlabel("gripper separation"); ax[0].set_ylabel(r"$\sigma_{\min}$, $w$")
    axk = ax[0].twinx()
    axk.plot(seps_taut, kappa, "--", color="0.45", label=r"$\kappa$")
    axk.set_ylabel(r"condition number $\kappa$", color="0.45")
    ax[0].legend(loc="upper right", fontsize=8)

    ax[1].plot(deltas, full, "-o", color=viz.ROD, ms=3,
               label="full state $\\|\\Delta s\\|$")
    ax[1].plot(deltas, feat, "-s", color=viz.GRIP_L, ms=3,
               label="midpoint-height feature")
    ax[1].set_title("(2) Observability: an insensitive feature", color=viz.INK,
                    fontweight="bold")
    ax[1].set_xlabel("antisymmetric gripper motion $\\delta$")
    ax[1].set_ylabel(r"$|\Delta s|$"); ax[1].legend(fontsize=8)

    ax[2].plot(seps_buck, lam, "-o", color=viz.GRIP_R, ms=3)
    ax[2].axhline(0, color="0.6", lw=1)
    ax[2].plot(seps_buck[cross], lam[cross], "o", color=viz.ROD, ms=9,
               label="buckling onset")
    ax[2].set_title("(3) Mechanical instability: buckling", color=viz.INK,
                    fontweight="bold")
    ax[2].set_xlabel("gripper separation  (decreasing = more compression)")
    ax[2].set_ylabel(r"$\lambda_{\min}(H_{\mathrm{energy}})$")
    ax[2].invert_xaxis(); ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(True, color="0.9"); a.set_axisbelow(True)
    viz.finish(fig, save_as="ex5_failure_modes.png")


if __name__ == "__main__":
    main()
