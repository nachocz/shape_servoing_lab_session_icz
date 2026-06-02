"""
Exercise 2: Choosing the shape representation
===============================================
Companion to section "Shape representation" of the notes.

Goal of this exercise
---------------------
The feature vector s is a *choice*. Different choices keep different information
about the rod and therefore "see" different changes. We compare three classic
representations of the SAME set of sampled points P = (p_1, ..., p_M):

    1. point coordinates   s = [x_1, y_1, ..., x_M, y_M]
    2. edge vectors        e_i = p_{i+1} - p_i
    3. curvature           kappa_i = turning angle between consecutive edges

We then apply a rigid transformation (translation, and translation+rotation) to
the rod, which does NOT change its shape, and measure ||delta s|| for each
representation. In general, the more a representation is invariant to rigid
motion, the less it reacts to a rigid transformation of the object.

What you have to do is marked with TODO. Run when finished:
    python ex2_representation_incomplete.py
"""
import numpy as np
import matplotlib.pyplot as plt

from dlo import Rod
import labviz as viz


# --------------------------------------------------------------------------- #
#  The three shape representations
# --------------------------------------------------------------------------- #
def rep_points(P):
    """Point coordinates: s = [x_1, y_1, ..., x_M, y_M] in R^{2M}."""
    # TODO (1a): flatten the (M, 2) array of points into a 1-D vector.
    return ...


def rep_edges(P):
    """Edge vectors e_i = p_{i+1} - p_i, flattened. Invariant to translation."""
    # TODO (1b): build the consecutive differences and flatten them.
    #            Hint: np.diff(P, axis=0).
    return ...


def rep_curvature(P):
    """Turning angle between consecutive edges. Invariant to rigid motion.

    theta_i is the direction of edge i; the curvature feature is the (wrapped)
    difference theta_{i+1} - theta_i.
    """
    edges = np.diff(P, axis=0)
    # TODO (1c): compute the tangent angle of each edge with np.arctan2,
    #            then the difference between consecutive angles.
    theta = ...
    dtheta = ...
    return np.arctan2(np.sin(dtheta), np.cos(dtheta))  # wrap to (-pi, pi]


# --------------------------------------------------------------------------- #
#  A rigid motion (does not deform the object)
# --------------------------------------------------------------------------- #
def rigid_motion(P, angle_deg=0.0, translation=(0.0, 0.0)):
    """Rotate P about its centroid by angle_deg, then translate."""
    a = np.deg2rad(angle_deg)
    # TODO (2): build the 2x2 rotation matrix R, rotate P about its centroid c,
    #           then add the translation. (P - c) @ R.T + c + translation.
    R = ...
    c = P.mean(axis=0)
    return ...


def main():
    rod = Rod()
    # A clear U-shape, sampled at M = 9 points.
    left, right = [-1.6, 1.6, -1.2], [1.6, 1.6, 1.2]
    P = rod.sample_points(rod.solve(left, right, warm_start=False), n_samples=9)

    reps = {"point coords": rep_points,
            "edge vectors": rep_edges,
            "curvature":    rep_curvature}

    motions = {"translation":        dict(angle_deg=0,  translation=(2.5, -0.5)),
               "translation+rotation": dict(angle_deg=25, translation=(2.5, -0.5))}

    print(f"{'representation':<16}" + "".join(f"{m:>22}" for m in motions))
    deltas = {}
    for name, f in reps.items():
        s0 = f(P)
        row = []
        for m, kw in motions.items():
            s1 = f(rigid_motion(P, **kw))
            d = np.linalg.norm(s1 - s0)
            deltas[(name, m)] = d
            row.append(d)
        print(f"{name:<16}" + "".join(f"{v:>22.3f}" for v in row))
    print("\n(units differ across rows, read each value as 'zero' vs "
          "'nonzero', not as a magnitude comparison.)")

    # ----- figure: the U before/after the rigid motion + a verdict bar chart -
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.5))

    P_moved = rigid_motion(P, **motions["translation+rotation"])
    axL.set_aspect("equal"); axL.grid(True, color="0.9"); axL.set_axisbelow(True)
    axL.plot(*P.T, "-o", color=viz.ROD, lw=2.5, ms=6, label="original")
    axL.plot(*P_moved.T, "-o", color=viz.GRIP_L, lw=2.5, ms=6,
             label="after rigid transformation")
    axL.set_title("Same shape, rigid transformation\n(translation + rotation)",
                  color=viz.INK, fontweight="bold")
    axL.legend(fontsize=9)

    names = list(reps)
    vals = [deltas[(n, "translation+rotation")] for n in names]
    bars = axR.bar(names, vals, color=[viz.ROD, viz.SAMPLE, viz.TARGET],
                   edgecolor=viz.INK)
    axR.set_ylabel(r"$\|\Delta s\|$  after rigid transformation")
    axR.set_title("How much each representation 'sees'\na rigid transformation",
                  color=viz.INK, fontweight="bold")
    for b, v in zip(bars, vals):
        axR.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=9)
    viz.finish(fig, save_as="ex2_representation.png")


if __name__ == "__main__":
    main()
