# Line search, fallback step-size, nonconvex optimization, targeted clean-label poisoning
## Abstract
In targeted clean-label poisoning, an update direction computed from the training loss need not be a descent direction for the adversarial loss. We study a retraining procedure that selects the step size by a line search on the adversarial loss and uses a fallback step size whenever the search is skipped or accepts no step size. We derive an upper bound on the minimum, over the first $K$ iterations, of the expected squared norm of the adversarial-loss gradient. The bound relates the fallback step sizes to the alignment of accepted descent directions with the negative adversarial-loss gradient. For an alignment lower bound proportional to $(k+1)^{-s}$, with $0\leq s<1$, and a fallback step size proportional to $(k+1)^{-q}$, with $q\geq 0$, the bound tends to zero if and only if $q>s$. In CIFAR-10 experiments with both Armijo and Wolfe line searches, each of the three decaying fallback schedules yielded a lower final-epoch adversarial-loss gradient norm, averaged over ten targets, than the corresponding constant schedule.

## Line-search experiments, organized into two independent directories.

| Directory | Experiment |
|---|---|
| [CleanLabel_Attack](CleanLabel_Attack/) | Clean-label data poisoning and line search diagnostics |
| [ToyExperience](ToyExperience/) | Two-dimensional problem with a circle of minimizers |

Only source code, configuration, dependencies, tests, and documentation are included.
Experimental results, generated figures, logs, datasets, poisons, and checkpoints are excluded.
The trigger input image `CleanLabel_Attack/patches/firefox.jpg` is retained as an input asset.
Notebook execution counts and outputs have been cleared.

## Clean-label experiments

```bash
cd CleanLabel_Attack
uv sync --group dev
uv run pytest
# Preview commands before launching experiments:
DRY_RUN=1 bash experiment/theory_diagnostics.sh brew schedules wolfe
```

See [the experiment guide](CleanLabel_Attack/docs/theory_experiments.md) for
Docker/GPU execution, poison caching, validation seeds, and diagnostics.
The clean-label experiments use the upstream defaults.
The imported CleanLabel code retains its [MIT license](CleanLabel_Attack/LICENSE.MD).

## Circle toy experiment

See [ToyExperience/README.md](ToyExperience/README.md) for setup and execution.
The current `scripts/toy_circle/` referenced by the manuscript was not tracked in
the source revision. This version restores the archived scripts and updates their
parameters to the manuscript setting, rather than claiming to be the missing original.
