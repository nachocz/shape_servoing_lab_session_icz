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
  code/                 the lab scripts and the rod back-end
    dlo.py              the elastic-rod simulator + true_jacobian oracle (provided)
    labviz.py           plotting helpers (provided; do not edit)
    ex1_setup.py             Exercise 1 (TODO)   + ex1_setup_solution.py
    ex2_representation.py    Exercise 2 (TODO)   + ex2_representation_solution.py
    ex3_offline_jacobian.py  Exercise 3 (TODO)   + ex3_offline_jacobian_solution.py
    ex4_control_loop.py      Exercise 4 (TODO)   + ex4_control_loop_solution.py
    ex5_failure_modes.py     Exercise 5 (TODO)   + ex5_failure_modes_solution.py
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

## Running the lab

Work from the `code/` directory so the scripts can import each other and the rod
back-end:

```bash
cd code
python ex1_setup.py             # then ex2, ex3, ex4, ex5 in order
python ex3_offline_jacobian.py  # each script imports what you wrote earlier
python ex1_setup_solution.py    # the worked answer for any exercise
```

Complete the exercises in order: each one imports functions from the earlier
scripts, so the controller is built up step by step. Each script prints a check
and saves a figure (`ex*.png`). If you run without a display, the windows are
skipped and only the figure files are written.

## The five exercises

You complete the scripts one exercise at a time; each imports the functions you
wrote in the earlier ones. Each corresponds to one section of `lecture_notes.pdf`
and has a time budget in `lab_handout.pdf`.

| exercise | file                      | topic                                                       |
|----------|---------------------------|-------------------------------------------------------------|
| 1        | `ex1_setup.py`            | the actuation and feature spaces, and the shape error `e`   |
| 2        | `ex2_representation.py`   | point coordinates vs. edge vectors vs. curvature            |
| 3        | `ex3_offline_jacobian.py` | estimate `J_hat` offline by regression, analyse its SVD     |
| 4        | `ex4_control_loop.py`     | close the loop with the pseudo-inverse and a Broyden update |
| 5        | `ex5_failure_modes.py`    | the controllability, observability, and buckling failures   |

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

The lab-figure files (`figs/ex*.png`) are produced by running the five
`code/exN_..._solution.py` scripts (each writes its own `ex*.png`); copy the
resulting `code/ex*.png` into `source/figs/` before rebuilding the handout if you
have changed an exercise.
