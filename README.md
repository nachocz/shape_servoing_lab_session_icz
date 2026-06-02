# Shape Servoing of Deformable Objects: Lab Session

A short, self-contained set of Python exercises that build, one step at a time, a
data-driven shape controller for a deformable linear object (a planar elastic
rod). Two grippers hold the rod; you command their end-effector poses, measure a
few points on the rod, and drive those points to a target by estimating and
inverting the interaction Jacobian.

This folder is everything you need: the lecture notes, the lab handout, the code,
and the Python requirements.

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
    exN_..._incomplete.py   the script you edit (look for TODO)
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
python ex1_setup_incomplete.py     # your version (fill in the TODOs first)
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
| 3 | `ex3_jacobian`       | build `J` by finite differences, read its SVD, invert it     |
| 4 | `ex4_estimation`     | offline least-squares fit, then the online Broyden update    |
| 5 | `ex5_failure_modes`  | the controllability, observability, and buckling failures    |

## Notation (control convention)

`n` is the state dimension and `m` the actuation dimension. The measured shape is
`s` in R^n (n = 10, five sampled points); the commanded end-effector pose is `r`
in R^m (m = 6, two 3-DoF grippers); the target is `s*` and the error is
`e = s* - s`. The interaction Jacobian `J` in R^(n x m) satisfies `ds = J dr`,
and `J_hat` is the estimate the controller uses.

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
