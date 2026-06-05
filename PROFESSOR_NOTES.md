# Professor's Notes

These notes accompany the shape-servoing lab. They give the intended solution for
every `TODO`, the numbers the students should obtain, and the main teaching
points and pitfalls for each exercise. The student-facing material is
`lecture_notes.pdf` (theory) and `lab_handout.pdf` (tasks and time budget).

## Summary

The lab builds a complete model-free shape controller for a planar elastic rod.
The controller's actuation space is the six-dimensional end-effector pose vector
$r=[x_L,y_L,\theta_L,x_R,y_R,\theta_R]^\top$; its feature space is the ten-dimensional
sampled-point vector $s=[x_1,y_1,\dots,x_5,y_5]^\top$. Two grippers impose EE
poses on the rod; the rod settles to an elastic equilibrium; a few sampled points
form the measured state; the controller drives that state to a target by estimating
and inverting the interaction Jacobian.

* Total time: about 2.5 to 3 hours, plus 10 minutes for environment setup.
* Prerequisites: linear algebra (matrix rank, least squares, the SVD and the
  pseudo-inverse) and basic Python with NumPy. No prior robotics is assumed.
* Each exercise is its own script (`ex1_setup.py` ... `ex5_failure_modes.py`),
  completed in order; each imports the functions written in the earlier ones. The
  `*_solution.py` files are the reference answers. Students choose the grasps
  (Exercise 1) and the exploration amplitudes (Exercise 3) themselves, so their
  exact numbers vary; the values below are for the suggested example.
* The rod simulator `dlo.py` and the plotting helpers `labviz.py` are provided
  and are not meant to be edited. Students may treat `dlo.py` as a black box: it
  returns the equilibrium shape for any commanded pose.

Notation follows the control convention: `n` is the state dimension (here 10) and
`m` the actuation dimension (here 6). The controller's actuation space is the
end-effector pose `r \in R^6` and its feature space is the sampled-point state
`s \in R^{10}`. The plant outputs the rod's true physical state `x` (its
equilibrium configuration); a perception step maps `x` to the feature vector `s`
that the controller uses. The Jacobian `J` is `n x m` and satisfies `ds = J dr`;
`J_hat` is its estimate.

A quick way to check a submission is to run the matching `exN_..._solution.py`
scripts and compare the printed numbers and saved figures against the student's.

---

## Exercise 1: the shape-servoing problem (about 15 min)

**Goal.** Define the controller's actuation and feature spaces, obtain the current
and target feature vectors, and compute the shape error the later controller will
reduce. There is no control yet; the student chooses two grasps and measures the
shape response for each.

**Intended solution.**

```python
# the student chooses two grasps, e.g.
left0,  right0  = [-3.0, 1.0, 0.0], [3.0, 1.0, 0.0]
left_t, right_t = [-3.5, 1.5, 0.5], [3.5, 0.5, -0.5]
# completes sampled_points (rod.solve then rod.sample_points), then:
P0, Pt = sampled_points(rod, left0, right0), sampled_points(rod, left_t, right_t)
s0, s_star = P0.reshape(-1), Pt.reshape(-1)
e = s_star - s0
```

**Expected output.**

```
Exercise 1: dim r = 6, dim s = 10, ||s* - s|| = 1.321
```
(for the suggested example grasps; a different choice gives a different `||e||`)

**Teaching points.** The actuation vector `r` is the end-effector pose, not a
joint configuration. The controller's state `s` is a feature vector chosen from
sensor samples, here flattened point coordinates, not the rod's true
infinite-dimensional shape. The arrows in the figure are the per-point
contributions to the shape error `e`.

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

## Exercise 3: offline Jacobian estimation (about 40 min)

**Goal.** Estimate the interaction Jacobian `J_hat^(0)` offline by least-squares
regression over exploration data, and characterise its conditioning from the SVD.
The controller never computes a "true" Jacobian; finite differences live only in
the rod's `true_jacobian` oracle, used in Exercise 5.

**Intended solution.**

```python
# (A) offline regression: explore each DoF, gather the changes, then least-squares fit
s0 = features(rod, *split_grasp(r0), warm_start=False)
for dof in range(6):
    for frac in explore_fracs:
        r = r0.copy(); r[dof] += frac * explore_amp[dof]
        s = features(rod, *split_grasp(r), warm_start=True)
        dR_cols.append(r - r0); dS_cols.append(s - s0)
dR = np.column_stack(dR_cols); dS = np.column_stack(dS_cols)
J_hat = dS @ np.linalg.pinv(dR)

# (B) SVD metrics
S = np.linalg.svd(J, compute_uv=False)
rank = int(np.sum(S > tol * S[0]))
w    = float(np.prod(S))             # manipulability
cond = float(S[0] / S[-1])           # condition number
```

**Expected output.**

```
Exercise 3: offline fit residual ||dS - J_hat dR|| = 0.307
            J_hat shape (10, 6), rank 6/6, w = 0.199, kappa = 16.9
```
(for the suggested grasps and exploration moves; the singular values appear in the figure)

**Teaching points.** The estimate is recovered from data alone -- there is no model.
Full column rank (6) means each gripper DoF produces an independent shape change. The
smallest singular value is the least-responsive direction and sets the conditioning; it
becomes the largest gain of `J_hat^+` in Exercise 4, so the first commanded step is
largest along it. The estimate's `kappa` (16.9) is close to the true Jacobian's (16.6),
a sign the regression is accurate.

**Pitfalls.** Students must build the *whole* regression -- gather `dR`, `dS`, then
`dS @ pinv(dR)` -- not solve columns by division. The exploration moves must span all
six DoF (we actuate each separately) and stay small enough to remain roughly linear.

---

## Exercise 4: closing the loop with an online update (about 40 min)

**Goal.** Close the loop: invert the offline estimate `J_hat^(0)` (from Exercise 3)
with the pseudo-inverse, and keep it current with the Broyden update, driving `s` to
the target.

**Intended solution.**

```python
# (A) Broyden rank-one update
return J_hat + np.outer(ds - J_hat @ dr, dr) / (dr @ dr)

# (B) the control loop (in main), starting from r0 and J_hat0 = offline_jacobian(...)
s_star = features(rod, left_t, right_t, warm_start=False)
r, Jh = r0.copy().astype(float), J_hat0.copy()
s = features(rod, *split_grasp(r), warm_start=False)
hist, actions = [np.linalg.norm(s_star - s)], []
for _ in range(max_iters):
    e = s_star - s
    if np.linalg.norm(e) < tol: break
    dr = gain * (np.linalg.pinv(Jh) @ e)
    s_prev = s.copy(); r = r + dr
    s = features(rod, *split_grasp(r), warm_start=True)
    ds = s - s_prev
    if USE_BROYDEN: Jh = broyden_update(Jh, dr, ds)
    actions.append(dr); hist.append(np.linalg.norm(s_star - s))
```

**Expected output.**

```
Exercise 4: control loop ||e|| 1.321 -> 0.010 in 97 iters  (gain 0.05, Broyden=True)
```
With `USE_BROYDEN = False` the same loop needs roughly 300 iterations.

**Teaching points.** The offline estimate is a good *local* model. As the rod deforms
away from where it was measured, a fixed estimate loses accuracy and the loop slows; the
Broyden update keeps it current, so convergence stays fast. The whole loop is the
student's to write -- the handout gives only high-level pseudocode.

**Pitfalls.** `np.outer` is needed to form the rank-one Broyden matrix; `*` would not.
The denominator `dr @ dr` can be small when the step is small -- the same term that
causes the buckling failure in Exercise 5, where a small `dr` paired with a large `ds`
injects a large spurious correction.

---

## Exercise 5: the three ways the loop fails (about 35 min)

**Goal.** Reproduce each failure mode and identify its numerical signature.

**Intended solution.**

```python
# (1) controllability: taut state, via the rod's true_jacobian oracle
S, _, w_s, k_s = svd_metrics(rod.true_jacobian([-sep/2, 1, 0], [sep/2, 1, 0]))
smin.append(S[-1]); w.append(w_s); kappa.append(k_s)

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
  least-responsive direction (Exercise 3 / 4); why does a fixed estimate slow but
  not stop convergence (Exercise 4); which failure modes share the signature
  `dr != 0, ds = 0` and how to tell them apart (Exercise 5).

## Extensions for stronger students

* Set `FEATURE` to curvature in Exercise 2 and compare the estimate and the
  conditioning in Exercise 3, and the convergence in Exercise 4.
* Make the rod floppier (`Rod(k_bend=1.0)`) or heavier (`Rod(gravity=1.0)`) and
  observe the effect on convergence and on the failure thresholds.
* In Exercise 4, plot `||J_hat - rod.true_jacobian(...)||` over the iterations to
  see how the Broyden estimate tracks the changing true Jacobian.

## Rebuilding figures and PDFs

The PDFs are provided. To rebuild them from `source/` (with the Python
environment active and a LaTeX distribution installed):

```bash
cd source
python make_figs.py            # regenerate fig_*.png used by lecture_notes
latexmk -pdf lecture_notes.tex
latexmk -pdf lab_handout.tex
```

The handout embeds the five `figs/ex*.png` files; each `exN` figure is written by
the matching `code/exN_..._solution.py`. Copy the resulting `code/ex*.png` into
`source/figs/` before rebuilding the handout if an exercise has changed.
