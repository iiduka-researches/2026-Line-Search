# Experiments supporting the theory

These experiments measure how the learning rate affects adversarial loss and attack success for a fixed poison.
The full CIFAR-10 experiment is pending. This guide covers the implementation and how to run it.

## Reproducibility of validation runs

The seed for each model in `--vruns N` depends on three inputs.

- `--vseed` (default 0)
- The poison key (`--poisonkey`)
- The run number `0, ..., N-1`

Model initialization, minibatch order, data augmentation, and other sources of randomness use separate seeds. The schedule and learning rate are excluded from seed derivation.
For a given poison and run number, all learning rates therefore use the same initialization, minibatch order, and data augmentation.

- Each validation run still gets a distinct model initialization when `--modelkey` is set.
- The output at `--stats_path` records each run's seeds and final results in `extra_stats.validation_runs`.
- Use `--deterministic` for strict GPU reproducibility. `experiment/theory_diagnostics.sh` always sets it.

## Measurements

Setting `--data_root DIR` records every training step during validation. The tests in `tests/` verify that enabling recording produces identical model weights.

Let $s_k=\theta_{k+1}-\theta_k$ be the actual displacement. It includes the effects of minibatching, momentum, weight decay, and the Wolfe line search. Let $\phi$ be the adversarial loss in eval mode and $G_k$ its gradient.
The diagnostics evaluate $\theta_k$ and $\theta_{k+1}$ using the same BatchNorm statistics.

| Type | Conditions |
|---|---|
| W | $\langle G_k,s_k\rangle<0$, and both the Armijo and curvature conditions hold |
| S1 | $\langle G_k,s_k\rangle<0$, the Armijo condition holds, the curvature condition fails, and $\langle G_{k+1},s_k\rangle>\langle G_k,s_k\rangle$ |
| S2 | $\langle G_k,s_k\rangle<0$, the Armijo condition holds, the curvature condition fails, and $\langle G_{k+1},s_k\rangle\le\langle G_k,s_k\rangle$ |
| O | $\langle G_k,s_k\rangle<0$, and the Armijo condition fails |
| U+ / U- | $\langle G_k,s_k\rangle\ge0$, with an increase / no increase in loss |
| N | Zero displacement |

Set the diagnostic constants with `--diag_c1` and `--diag_c2`. They default to the values from `--wolfe` when provided, and to $c_1=10^{-4}$ and $c_2=0.9$ otherwise.

| Quantity in the theory | Columns in `scripts/summarize_wolfe_diagnostics.py` |
|---|---|
| Fractions of the four descent step types and the U+ and U- types | `fraction_W`, `fraction_S1`, `fraction_S2`, `fraction_O`, `fraction_U+`, `fraction_U-` |
| Fraction of negative inner products and fraction of those that satisfy Wolfe | `fraction_descent`, `wolfe_given_descent` |
| $\sum_{k\in W}\cos^2\vartheta_k$ | `sum_cos2_wolfe` |
| Contributions to the change in loss | `loss_change_W` and related columns, `loss_change_between_steps` |
| Ratio of ascent to descent | `sum_inner_ascent`, `sum_inner_sufficient_descent`, `rise_to_fall_ratio` |
| Displacement since the last Wolfe step and its upper bound | `move_since_last_wolfe`, `last_wolfe_cos`, `last_wolfe_bound` |
| Cumulative learning-rate quantities | `lr_sum`, `lr_squared_sum` |
| Final outcomes | `target_acc`, `target_margin`, `final_adv_norm` |

The $\ell$ in `last_wolfe_bound` uses the maximum observed secant curvature as an empirical proxy for the smoothness constant.
`loss_change_between_steps` measures the loss change due to updated BatchNorm statistics. It reflects departures from the assumption that $\mathcal L_{\rm adv}$ is a fixed function.

Set `--diag_full_grad_every N` to measure the full gradients every N epochs and at the final epoch. The measurements include the following columns in `full_gradients.csv`.

- `cos_adv_poison` gives $\cos_P$.
- `clean_to_poison_ratio` gives $r=(1-p)\|g_c\|/(p\|g_P\|)$.
- `poison_component_ratio` gives $\langle\nabla\mathcal L_{\rm adv},g_P\rangle/\|\nabla\mathcal L_{\rm adv}\|^2$, corresponding to $\kappa$.
- `inner_adv_train`, `inner_adv_clean`, and `inner_adv_poison` give the inner-product decomposition.

## Running the experiments

```bash
experiment/theory_diagnostics.sh brew
experiment/theory_diagnostics.sh schedules wolfe placebo replay mass
experiment/theory_diagnostics.sh summarize
```

For Docker, run `experiment/docker_theory.sh` on the host. It passes the configuration environment variables and the host's Git commit to the container.

```bash
experiment/docker_theory.sh brew schedules
```

Set `DRY_RUN=1` to preview the commands. Use environment variables to change the settings.

The clean model loads from `PRETRAIN_PATH`, which defaults to `pretrain/ResNet18-CIFAR10-cosine-90epoch.pt`. If the file is missing, `brew` trains the model once and saves it.

`brew` creates the poison once per key, and all subsequent conditions load the same file. It reuses previously generated poisons. Any other stage fails if the poison file is missing.
The randomly selected default keys are `20058 646 95982 59929 94299 92835 94004 76222`. Override them with `POISONKEYS`. These runs omit `--pmix`.

| Stage | What it does |
|---|---|
| `brew` | Generates and caches the poisons |
| `schedules` | Trains with the Cosine, Linear, Step, ReduceLROnPlateau, and constant schedules without line search |
| `mass` | Varies the schedule shape while matching the cumulative learning rate |
| `wolfe` | Runs the existing Wolfe line search, a variant that applies the accepted step sizes directly, and its baseline |
| `placebo` | Shuffles Wolfe step sizes within each epoch before applying them |
| `replay` | Replays Wolfe step sizes without using the attack objective, using the same seed, a different seed, or epoch averages |
| `drop` | Uses Step to reduce the learning rate once to one-tenth of its value. `DROP_EPOCHS` (default `6 10 14 20 26`) sets the drop epochs. Condition names follow `drop{epoch}`. |
| `constgrid` | Trains at each constant learning rate in `CONST_LRS` (default `0.005 0.01 0.02 0.1 0.2`). The `base_constant` condition already covers 0.05. Condition names follow `const{learning_rate}`. |
| `tail` | Holds the learning rate at `TAIL_LR` (default 0.05), then drops it to one-tenth at each candidate epoch in `TAIL_EPOCHS` (default `30 35 38`). Condition names follow `tail{learning_rate}_{epoch}`. |
| `floor` | Sets the Cosine endpoint via `--lr_min` to each value in `FLOOR_LRS` (default `0.001 0.005 0.01 0.02`). Condition names follow `cosfloor{final_value}`. |
| `switch` | Holds the learning rate at `CONSTANT_LR` (default 0.05), then switches to Wolfe line search at each candidate epoch in `SWITCH_EPOCHS` (default `10 20 30`). At the same epochs it runs a placebo and a control that only drops the learning rate to one-tenth of its value, equivalent to the `tail` run. Condition names follow `switch{learning_rate}_{epoch}`, `switchplacebo{learning_rate}_{epoch}`, and `tail{learning_rate}_{epoch}`. |
| `shapes` | Uses peak `LR` for a single triangular cycle (`cyclic`, LR/100 → LR → LR/100, with momentum cycling between 0.9 and 0.8) and a cosine schedule with restarts (`cosine_warm`, restarting every quarter of the total epoch count). Condition names are `shape_cyclic` and `shape_cosine_warm`. |
| `lowcos` | Runs a cosine schedule for each peak in `LOWCOS_LRS` (default `0.01`). Condition names follow `lowcos{learning_rate}`. |
| `index` | Rebuilds `index.sqlite`, the index of all runs |
| `summarize` | Writes per-run summaries, per-condition summaries, and comparisons across conditions as CSVs in `results/theory/` |

- Pass poison-generation options such as `--attackiter` and `--restarts` through `EXTRA_ARGS` so that cache validation sees them. `BREW_ARGS` applies only to brewing.
- Choose `BUDGET` and `EPS` to keep the baseline attack success rate (ASR) between 30% and 70%. Differences become hard to see when ASR saturates.
- Run `wolfe` before `placebo` and `replay`, which use its results.
- Set `SAVE_FINAL_PARAMS=1` to save the final parameters. Compare two conditions' trajectories with `scripts/compare_lr_perturbation.py data condition_a condition_b --output output.csv`. This uses about 45 MB per run for ResNet18.
- Check cumulative learning-rate quantities with `scripts/lr_schedule_mass.py`.
- `--lr_min` sets the final learning rate for Cosine and Linear. Omitting it uses 0 and preserves the existing run IDs.
- `--step_milestones` sets the epochs when Step drops the learning rate to one-tenth of its value. Omitting it keeps the original milestones `epochs/2.667`, `epochs/1.6`, and `epochs/1.142`, and preserves the existing run IDs.

### Running through the job queue

On the host, enqueue jobs with task spooler (`tsp`) to run on GPUs 6 and 7.

```bash
POISONKEYS="20058 94004 95982" VRUNS=4 experiment/enqueue_theory.sh drop constgrid
experiment/tq -l          # List jobs
experiment/tq -t ID       # Follow job output
experiment/tq -k ID       # Stop the job and its container
```

- Each poison key and stage pair gets one job. Stages for the same key run in the requested order, with each job requiring the preceding stage to succeed. Different keys run concurrently, and each freed GPU takes the next job.
- Enqueuing a job captures the current values of the configuration environment variables.
- The queue ends with jobs for `index` and `summarize` unless `SUMMARIZE=0`. They run after all other jobs finish and record any failures in the logs.
- Logs are stored at `logs/queue/{timestamp}_{stage}-pk{key}.log`.
- Each key writes its tables to `data/tables/{TAG}/pk{key}/` to prevent concurrent jobs from appending to the same table.
- `experiment/gpu_run.sh` accepts only GPUs 6 and 7.
- Restarting the server clears the queue. Completed runs stay in `data/`, so re-enqueuing the jobs resumes from where they left off.

## Data storage and management

```text
data/                              # Configurable with DATA_ROOT and excluded from Git
├── runs/{run_id}/
│   ├── meta.json                  # Settings, seeds, results, code version, execution environment
│   ├── stats.json                 # Per-epoch statistics
│   ├── steps.npz                  # Per-step measurements
│   └── final_params.pt            # Present only with --diag_save_final_params
├── poisons/{poison_hash}.pt        # Poisons used in runs
├── poison_cache/                  # Poison cache created by brew
├── tables/                        # Existing tables with one row appended per run
└── index.sqlite                   # Search index that can be rebuilt after deletion
results/theory/                    # Summary CSVs for the paper, tracked in Git
```

- **Storing runs.** A run ID is derived from the condition name, settings, poison, seed, and run number. Changing any of these creates a separate run and preserves existing data.
- **Resuming runs.** The scripts load completed runs from disk and skip training for them. Rerun the script after an interruption to resume. If you increase `VRUNS`, only the additional runs need training.
- **Incomplete runs.** The scripts write into `runs/.{run_id}-*` and move the data to the final run directory when writing finishes. The scripts ignore temporary directories left by forced termination, so you can delete them.
- **Rerunning after a code change.** The run ID excludes the code version, so an existing run will still count as complete. Use a label such as `--run_revision after-fix` to save a separate run. `meta.json` records the code version in `git_commit` and `git_dirty`. In Docker, `experiment/docker_theory.sh` passes those values from the host because the container lacks the Git repository.
- **Backing up and combining runs.** You can sync `data/` as-is. Unique run IDs let you combine `runs/` and `poisons/` from multiple machines by copying them. Run `index` after combining them.

To query the run index, use SQLite.

```bash
scripts/build_run_index.py data
sqlite3 data/index.sqlite \
  "select condition, count(*), avg(target_acc), avg(target_margin) from runs where budget = 0.01 and eps = 16 group by condition"
```

`summarize_wolfe_diagnostics.py` stops with an error if runs with the same condition name span multiple configurations. Use a filter such as `--filter budget=0.01` to select a specific configuration.

## Differences between the paper and the implementation

These differences remain in the implementation and need checking when writing the paper.

1. **Under the default Wolfe settings, the applied step size cannot increase.** `wolfe_lr_max_factor=1.0` and `wolfe_scheduler_cap` cap it at the previous step size and the scheduler value, and `wolfe_lr_ema=0.9` smooths it. The line search explores larger step sizes, but the cap prevents those increases from carrying over to the applied step.
2. **The Wolfe check and the parameter update use different step sizes.** The line search checks the step size before smoothing and uses the minibatch gradient as its direction. The actual update includes momentum, Nesterov acceleration, and weight decay. `applied_wolfe_given_accept` measures the discrepancy.
3. **The line search evaluates the adversarial loss in train mode.** It computes BatchNorm statistics from target images alone. ASR evaluation and gradients from `--track_alignment` without line search use eval mode. The ACML comparison of gradient norms with and without Wolfe includes this mode difference.
4. **Step changes the learning rate at epochs 14, 24, and 35.** The paper lists 15, 25, and 35.
5. **Cosine and Linear end at 0.** The paper lists $10^{-6}$. An epoch has 391 steps, but the scheduler is built for 390 steps per epoch. Over the final 40 steps, Linear stays at 0 and Cosine rises slightly.
6. **The optimizer uses Nesterov momentum.** The paper specifies a momentum value of 0.9 and leaves the variant unspecified.
