# 2026-Line-Search

Line-search experiments, organized into two independent directories.

| Directory | Experiment |
|---|---|
| [CleanLabel_Attack](CleanLabel_Attack/) | Clean-label data poisoning and Wolfe diagnostics |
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
