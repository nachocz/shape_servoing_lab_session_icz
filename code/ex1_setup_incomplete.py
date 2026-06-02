"""
Exercise 1: The shape-servoing problem
========================================
Companion to section "Setup" of the notes.

Goal of this exercise
---------------------
Get comfortable with the two spaces the whole tutorial lives in:

    * the ACTUATION space   r in R^6  , what we command (two 3-DoF grippers),
    * the FEATURE space     s in R^10 , what we measure (5 sampled points).

The control problem is simply: find a grasp r so that the measured shape s
matches a target shape s*. Here we just *set up* that problem, build a
nominal grasp and a target grasp, measure both shapes, and read off the initial
shape error e = s* - s. Later exercises will actually reduce e to zero.

What you have to do is marked with TODO. Run when finished:
    python ex1_setup_incomplete.py
"""
import numpy as np

from dlo import Rod, grasp_vector, split_grasp
import labviz as viz


def main():
    rod = Rod()                       # the deformable object (a black box)

    # ----- the actuation vector r in R^6 -------------------------------------
    # A grasp is two 3-DoF poses (x, y, theta) stacked together.
    left0  = [-3.0, 1.0, 0.0]
    right0 = [ 3.0, 1.0, 0.0]
    # TODO (1): build the 6-vector r0 from left0 and right0.
    #           Hint: grasp_vector(left, right).
    r0 = ...

    # A (reachable) target grasp, it defines the target shape s*.
    left_t  = [-2.70, 1.45,  0.35]
    right_t = [ 3.05, 0.55, -0.40]
    r_target = grasp_vector(left_t, right_t)

    # ----- the feature vector s in R^{2M} ------------------------------------
    # Solve the rod equilibrium for each grasp and sample M=5 points along it.
    nodes0 = rod.solve(left0, right0, warm_start=False)
    pts0   = rod.sample_points(nodes0)
    s0     = pts0.reshape(-1)                             # state s in R^10

    nodes_t = rod.solve(left_t, right_t, warm_start=False)
    pts_t   = rod.sample_points(nodes_t)
    s_star  = pts_t.reshape(-1)                           # target state s*

    # ----- the shape error e = s* - s ----------------------------------------
    # TODO (2): compute the error vector e and its Euclidean norm err_norm.
    e = ...
    err_norm = ...

    print(f"actuation r in R^{r0.size}      (two 3-DoF grippers)")
    print(f"feature   s in R^{s0.size}     ({s0.size // 2} sampled points)")
    print(f"initial shape error ||s* - s|| = {err_norm:.3f}")

    # ----- visualise the problem ---------------------------------------------
    fig, ax = viz.new_axes(f"The control problem:  reduce  ||s* - s|| = "
                           f"{err_norm:.2f}  to 0")
    viz.draw_rod(ax, nodes_t, color=viz.TARGET, lw=2.0, alpha=0.9,
                 label="target rod")
    viz.draw_samples(ax, pts_t, color=viz.TARGET, s=60, label="target state s*")
    viz.draw_rod(ax, nodes0, label="current rod")
    viz.draw_samples(ax, pts0, label="current state s")
    viz.draw_grippers(ax, left0, right0)
    for p, q in zip(pts0, pts_t):
        ax.annotate("", xy=q, xytext=p,
                    arrowprops=dict(arrowstyle="->", color="0.4", lw=1.0))
    viz.legend_below(ax, ncol=4, fontsize=8)   # below the axes -> no overlap
    viz.finish(fig, save_as="ex1_setup.png")


if __name__ == "__main__":
    main()
