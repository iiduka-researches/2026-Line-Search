# ToyExperience

This directory implements the problem with a circle of minimizers from Section 4.1 of the manuscript.

- The training loss is `L_N(x) = (||x||² - 1)² / 4`, with the unit circle as the set of minimizers.
- The adversarial loss is `L_adv(x) = ||x - (1.05, 0)||² / 2`.
- The initial point is `(-0.6, 0.8)`, with independent Gaussian noise of covariance `0.01 I`.
- The Armijo search uses an initial step size of 0.5, a shrinkage factor of 0.5, a constant of `1e-4`, and at most 30 attempts.
- Fallbacks include zero, geometric decay, `beta/j^q` (`q = 1, 0.75, 0.5, 0.25, 0`), and the previous step size.
- The window comparison uses `[1e-4, 0.2]` and `[1e-2, 0.2]`, with `beta/j` as the fallback.
- The comparison includes controls without line search. Here `beta=0.5` and `j=k+1`.

## Running the experiment

```bash
cd ToyExperience
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
# Smoke test at a reduced scale
python run_all.py --runs 4 --iterations 100
# Full experiment from the paper (200 trials × 100,000 iterations per condition)
python run_all.py
```

All JSON files and generated figures go into `results/`, which Git ignores.
Use `--skip-plots` to skip figure generation. Each condition keeps the fixed seed from the original code.
`gA` and `gN` are averages over trials at logarithmically spaced iterations. `nu` is the ratio of weighted averages within each interval.

## Source and changes

This directory restores earlier versions of the experiment scripts.

| File in this directory | Source file |
|---|---|
| `grid_conf.py` | `archive/grid_conf_before_abar_1130.py` |
| `plot_conf_cases.py` | `archive/plot_conf_cases_before_abar_1130.py` |
| `plot_circle_sketch.py` | `archive/plot_circle_sketch_sig05_1129.py` |

The simulation defaults are `SIG=0.1` and `CX=1.05`, with a window upper bound of 0.2.
The upper bound for the other conditions is 0.5. Each JSON file records the parameters used.
The plotting scripts read from `results/`. The window legend and the trajectory plot's noise level were updated, with the latter set to 0.1.
`run_all.py` runs all conditions and organizes the outputs.

The restored figures differ from the paper's figures in details such as the trajectory inset, which is absent here.
Numerical agreement with the published results and figures is unverified. This directory contains only the code for generating results.
