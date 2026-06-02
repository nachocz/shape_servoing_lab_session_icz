# Shape Servoing of Deformable Objects: Lab Session

This repository is a self-contained lab session on Jacobian-based shape servoing
of a deformable object. The object is a planar elastic rod held at both ends by
two robot grippers. Each robot imposes an end-effector pose on its end of the rod;
a perception step measures a small set of points along the rod; and a controller
adjusts the poses so that those points reach a target configuration. The controller
uses no mechanical model of the rod. Instead it estimates the interaction Jacobian,
the local linear map from gripper motion to shape change, from measured data and
inverts it to compute each command.

The folder contains the lecture notes, the lab handout, the exercise code, and the
Python requirements. Everything needed to run the lab is included.

## Contents

```
shape_servoing_lab_session/
  README.md             this file (setup and how to run)
  PROFESSOR_NOTES.md    guide for the professor (worked solutions, teaching points)
  requirements.txt      Python dependencies
  lecture_notes.pdf     the theory: An Introduction to Jacobian-Based Shape Servoing
  lab_handout.pdf       the lab sheet: tasks, time budget, expected output
  code/                 the exercises and the rod back-end
    dlo.py              the elastic-rod simulator (provided; do not edit)
    labviz.py           plotting helpers (provided; do not edit)
    exN_..._incomplete.py   the file to complete (marked TODO)
    exN_..._solution.py     the worked answer, for reference
  source/               LaTeX sources and the figure-generation script (optional)
```

## Prerequisites

* Python 3.10 or newer.
* The packages in `requirements.txt`: `numpy`, `scipy`, `matplotlib`.
* A LaTeX distribution is needed only if you want to rebuild the PDFs from
  `source/`. It is not needed to do the lab.

## Environment setup

Create a virtual environment and install the dependencies.

On Windows (PowerShell):

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running the exercises

Work from the `code/` directory so the scripts can import the rod back-end:

```bash
cd code
python ex1_setup_incomplete.py     # complete the TODOs, then run
python ex1_setup_solution.py       # the worked answer
```

Each script prints a few numbers and saves one figure (for example
`ex1_setup.png`) next to itself. If you run without a display, the window is
skipped and only the figure file is written.

## The five exercises

Work through them in order. Each one corresponds to one section of
`lecture_notes.pdf` and has a time budget in `lab_handout.pdf`.

| # | file stem            | topic                                                        |
|---|----------------------|--------------------------------------------------------------|
| 1 | `ex1_setup`          | the actuation and feature spaces, and the shape error `e`    |
| 2 | `ex2_representation` | point coordinates vs. edge vectors vs. curvature             |
| 3 | `ex3_jacobian`       | build `J` by finite differences, analyse its SVD, invert it  |
| 4 | `ex4_estimation`     | offline least-squares fit, then the online Broyden update    |
| 5 | `ex5_failure_modes`  | the controllability, observability, and buckling failures    |

## Notation (control convention)

In the control convention used throughout, `n` is the state (feature) dimension and
`m` the actuation dimension. The measured shape is `s` in R^n, with `n = 2P = 10`
obtained from `P = 5` sampled points; the commanded end-effector pose is `r` in R^m,
with `m = 6` (two grippers, three degrees of freedom each). The target shape is `s*`
and the shape error is `e = s* - s`. The interaction Jacobian `J` in R^(n x m)
satisfies `ds = J dr`, and `J_hat` is the estimate the controller uses.

## Rebuilding the documents (optional)

From `source/`, with the Python environment active and a LaTeX distribution
installed:

```bash
cd source
python make_figs.py            # regenerate fig_*.png from the rod physics
latexmk -pdf lecture_notes.tex
latexmk -pdf lab_handout.tex
```

The lab-figure files (`figs/ex*.png`) are produced by running the solution
scripts; copy the resulting `code/ex*.png` into `source/figs/` before rebuilding
the handout if you have changed an exercise.
