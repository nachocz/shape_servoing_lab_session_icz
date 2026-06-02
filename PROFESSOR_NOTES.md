# Professor's Notes

These notes accompany the shape-servoing lab. They give the intended solution for
every `TODO`, the numbers the students should obtain, and the main teaching
points and pitfalls for each exercise. The student-facing material is
`lecture_notes.pdf` (theory) and `lab_handout.pdf` (tasks and time budget).

## Summary

The lab builds a complete model-free shape controller for a planar elastic rod.
Two grippers impose end-effector poses on the rod; the rod settles to an elastic
equilibrium; a few sampled points form the measured state; the controller drives
that state to a target by estimating and inverting the interaction Jacobian.

* Total time: about 2.5 to 3 hours, plus 10 minutes for environment setup.
* Prerequisites: linear algebra (matrix rank, least squares, the SVD and the
  pseudo-inverse) and basic Python with NumPy. No prior robotics is assumed.
* Each exercise is one script with a few `TODO` lines. Students edit
  `exN_..._incomplete.py`; `exN_..._solution.py` is the reference answer.
* The rod simulator `dlo.py` and the plotting helpers `labviz.py` are provided
  and are not meant to be edited. Students may treat `dlo.py` as a black box: it
  returns the equilibrium shape for any commanded pose.

Notation follows the control convention: `n` is the state dimension (here 10) and
`m` the actuation dimension (here 6). The plant outputs the rod's true physical
state `x` (its equilibrium configuration); a perception step maps `x` to the
feature vector `s` in R^n that the controller uses. The Jacobian `J` is `n x m`
and satisfies `ds = J dr`; `J_hat` is its estimate.

A quick way to check a submission is to diff the student output against the
solution output, or to run the matching `_solution.py` and compare the printed
numbers and the saved figure.

---

## Exercise 1: the shape-servoing problem (about 15 min)

**Goal.** Make the two spaces concrete and measure the quantity the controller
minimises. There is no control yet.

**Intended solution.**

```python
r0 = grasp_vector(left0, right0)      # TODO (1): stack two 3-DoF poses into R^6
e  = s_star - s0                      # TODO (2): the shape error
err_norm = np.linalg.norm(e)
```

**Expected output.**

```
actuation r in R^6      (two 3-DoF grippers)
feature   s in R^10     (5 sampled points)
initial shape error ||s* - s|| = 1.302
```

**Teaching points.** The actuation vector `r` is the end-effector pose, not a
joint configuration. The state `s` is a choice (here, sampled point coordinates),
not the rod's true infinite-dimensional shape. The arrows in the figure are the
per-point contributions to `e`.

---

## Exercise 2: choosing the shape representation (about 25 min)

**Goal.** Show that the feature vector is a design choice, and that its
invariance to rigid motion is what determines how much it reacts to a rigid
transformation of the object.

**Intended solution.**

```python
def rep_points(P):
    return P.reshape(-1)

def rep_edges(P):
    return np.diff(P, axis=0).reshape(-1)

def rep_curvature(P):
    edges  = np.diff(P, axis=0)
    theta  = np.arctan2(edges[:, 1], edges[:, 0])   # tangent angle per edge
    dtheta = np.diff(theta)                          # turning angle
    return np.arctan2(np.sin(dtheta), np.cos(dtheta))

def rigid_motion(P, angle_deg=0.0, translation=(0.0, 0.0)):
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)],
                  [np.sin(a),  np.cos(a)]])
    c = P.mean(axis=0)
    return (P - c) @ R.T + c + np.asarray(translation)
```

**Expected output.**

```
representation             translation  translation+rotation
point coords                     7.649                 7.794
edge vectors                     0.000                 0.689
curvature                        0.000                 0.000
```

**Teaching points.** Point coordinates change under any rigid motion. Edge
vectors are invariant to translation but not to rotation. Curvature (the turning
angle between consecutive edges) is invariant to both, so it encodes shape alone.
This is the same property that produces the observability failure in Exercise 5:
a representation that ignores a deformation cannot be controlled along it.

**Pitfalls.** The values have different units (metres for points and edges,
radians for curvature), so they should be read as zero or non-zero, not compared
in magnitude across rows. The angle wrapping (`arctan2(sin, cos)`) matters only
when turning angles approach +/- pi.

---

## Exercise 3: the interaction Jacobian and its inverse (about 40 min)

**Goal.** Build `J = ds/dr` by finite differences, characterise its rank and
conditioning from the singular values, and close the control loop with the
pseudo-inverse.

**Intended solution.**

```python
# (A) central-difference column
s_plus  = rod.shape_state(*split_grasp(rp), n_samples, warm_start=False)
s_minus = rod.shape_state(*split_grasp(rm), n_samples, warm_start=False)
J[:, j] = (s_plus - s_minus) / (2 * eps)

# (B) SVD metrics
manip = float(np.prod(S))            # manipulability w = product of singular values
cond  = float(S[0] / S[-1])          # condition number kappa = sigma_max / sigma_min

# (C) pseudo-inverse control step
Jpinv = np.linalg.inv(J.T @ J) @ J.T   # or np.linalg.pinv(J)
dr    = gain * (Jpinv @ e)
```

**Expected output.**

```
J has shape (10, 6)  (10 shape features x 6 gripper DoF)
singular values: [2.477 1.585 1.32  0.918 0.275 0.149]
rank = 6/6     manipulability w = 0.195     condition number kappa = 16.6
shape error ||e||: 1.302 -> 0.010  in 82 iterations  (gain alpha = 0.05)
```

**Teaching points.** The Jacobian is the local slope of the rod's response. Full
column rank (6) means each gripper DoF produces an independent shape change. The
small gain (alpha = 0.05) is deliberate: it produces a long, smooth error curve
that is easy to read, and the per-iteration action `dr` shrinks to zero as the
error vanishes. Ask students to relate the smallest singular value (0.149) to the
largest entries of `J_hat^+` and to the size of the first commanded step.

**Pitfalls.** The pseudo-inverse here is the left inverse `(J^T J)^{-1} J^T`,
valid because `J` is tall and full column rank. `np.linalg.pinv(J)` is the robust
alternative and gives the same result. A larger gain converges in fewer steps but
makes the trends harder to read; suggest `alpha = 0.3` as a contrast.

---

## Exercise 4: estimating and updating the Jacobian (about 40 min)

**Goal.** Replace the known Jacobian with an estimate. Fit it offline by least
squares, then keep it current online with the Broyden update.

**Intended solution.**

```python
# (A) offline least-squares fit
J_hat = dS @ np.linalg.pinv(dR)

# (B) Broyden rank-one update
return J_hat + np.outer(ds - J_hat @ dr, dr) / (dr @ dr)
```

**Expected output.**

```
offline fit residual ||dS - J_hat dR||_F = 0.307
offline estimate error ||J_hat - J_true||_F = 0.135
fixed   J_hat:  1.32 -> 0.010  in 307 iters  (slow)
Broyden J_hat:  1.32 -> 0.010  in 97 iters  (~3x faster, gain alpha = 0.05)
```

**Teaching points.** The offline fit recovers a good local Jacobian from the
calibration data. As the rod deforms away from the calibration pose, a fixed
estimate loses accuracy, so the loop converges slowly; the Broyden update keeps
the estimate current and convergence stays fast. The top panel of the figure
shows the relation `ds = J_hat dr` as column vectors: the residual
`ds - J_hat dr` is exactly what the update corrects.

**Pitfalls.** `np.outer` is needed to form the rank-one matrix; `*` would not.
The denominator `dr @ dr` can be small when the step is small. This is the same
term that causes the buckling failure in Exercise 5, where a small `dr` paired
with a large `ds` injects a large spurious correction. Worth previewing here.

---

## Exercise 5: the three ways the loop fails (about 35 min)

**Goal.** Reproduce each failure mode and identify its numerical signature.

**Intended solution.**

```python
# (1) controllability: taut state
smin.append(S[-1]); w.append(np.prod(S)); kappa.append(S[0] / S[-1])

# (2) observability: antisymmetric motion (left up, right down)
left  = [-3.0, 1.0 + d, 0.0]
right = [ 3.0, 1.0 - d, 0.0]

# (3) mechanical instability: the buckling eigenvalue
return np.array([rod.straight_min_eig(sep, y=1.0) for sep in separations])
```

**Expected output.**

```
(1) taut:   sigma_min 0.149 -> 0.015,  kappa 17 -> 117
(2) observ: full-state ||ds|| up to 1.20, but midpoint feature stays <= 0.0000
(3) buckle: lambda_min crosses 0 near separation 6.00
```

**Teaching points.** Each failure maps to one precondition of the loop.
Controllability is a rank loss in the columns of `J` (the taut rod stops
responding to outward motion). Observability is a rank loss in the rows (a
symmetric feature does not register an antisymmetric deformation). Mechanical
instability breaks the linear model itself: at the buckling separation the
straight equilibrium loses stability, and no finite Jacobian describes the jump.
The observability run uses a gravity-free rod so the midpoint feature is exactly
zero; with gravity it drifts slightly, which is a good discussion point about
real, imperfect symmetry.

**Pitfalls.** The taut sweep runs over separations from the rod's rest length
(6.0) upward, where the rod is in tension. The buckling sweep runs from above the
rest length down into compression; the zero crossing is the buckling onset.

---

## Assessment suggestions

* Per exercise, a quick check is that the printed numbers match the solution and
  the saved figure looks like the one embedded in `lab_handout.pdf`.
* Good short questions: why is the first commanded step largest along the
  least-responsive direction (Exercise 3); why does a fixed estimate slow but not
  stop convergence (Exercise 4); which failure modes share the signature
  `dr != 0, ds = 0` and how to tell them apart (Exercise 5).

## Extensions for stronger students

* Re-run Exercise 3 with the curvature features from Exercise 2 and compare the
  Jacobian and the conditioning.
* Make the rod floppier (`Rod(k_bend=1.0)`) or heavier (`Rod(gravity=1.0)`) and
  observe the effect on convergence and on the failure thresholds.
* In Exercise 4, plot `||J_hat - J_true||` over the iterations to see how the
  Broyden estimate tracks the changing true Jacobian.

## Rebuilding figures and PDFs

The PDFs are provided. To rebuild them from `source/` (with the Python
environment active and a LaTeX distribution installed):

```bash
cd source
python make_figs.py            # regenerate fig_*.png used by lecture_notes
latexmk -pdf lecture_notes.tex
latexmk -pdf lab_handout.tex
```

The handout embeds the five `figs/ex*.png` files. These are produced by running
the solution scripts (`code/exN_..._solution.py`), which write `ex*.png` next to
themselves; copy those into `source/figs/` before rebuilding the handout if an
exercise has changed.
