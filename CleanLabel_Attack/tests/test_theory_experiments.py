"""End-to-end checks of validation seeds, diagnostics and step-size replay on tiny data."""

import copy
import sqlite3

import build_run_index
import compare_lr_perturbation as compare
import lr_schedule_mass as masses
import numpy as np
import pytest
import summarize_wolfe_diagnostics as summarize
import torch

import forest
from forest.run_store import RunStore, code_version
from forest.utils import derive_validation_run_seeds
from forest.victims.diagnostics import (
    STEP_ASCENT_DOWN,
    STEP_ASCENT_UP,
    STEP_NEGATIVE_CURVATURE,
    STEP_NO_MOVE,
    STEP_OVERSHOOT,
    STEP_TOO_SMALL,
    STEP_WOLFE,
    LearningRateReplay,
    classify_step,
)

SETUP = dict(device=torch.device("cpu"), dtype=torch.float, non_blocking=False)


class TinyImages(torch.utils.data.Dataset):
    classes = [str(item) for item in range(10)]
    data_mean = [0.5, 0.5, 0.5]
    data_std = [0.25, 0.25, 0.25]

    def __init__(self, size, seed):
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.rand(size, 3, 32, 32, generator=generator)
        self.labels = [index % 10 for index in range(size)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index], index

    def get_target(self, index):
        return self.labels[index], index


@pytest.fixture(autouse=True)
def tiny_data(monkeypatch):
    monkeypatch.setattr(
        "forest.data.kettle_base.construct_datasets",
        lambda *args, **kwargs: (TinyImages(40, 1), TinyImages(20, 2)),
    )
    torch.set_num_threads(1)


def parse_args(*extra):
    return forest.options().parse_args(
        [
            "--net", "ConvNetBN",
            "--poisonkey", "3",
            "--budget", "0.1",
            "--epochs", "3",
            "--batch_size", "8",
            "--vruns", "2",
            "--scheduler", "none",
            "--lr", "0.05",
            *extra,
        ]
    )


def poison_for(kettle):
    generator = torch.Generator().manual_seed(9)
    return 0.05 * torch.randn(len(kettle.poison_ids), 3, 32, 32, generator=generator)


def run_validation(tmp_path=None, global_seed=None, **options):
    """Run validation and return final weights per run, the victim and the kettle."""
    extra = []
    for key, value in options.items():
        extra.append(f"--{key}")
        if isinstance(value, (list, tuple)):
            extra.extend(str(item) for item in value)
        elif value is not True:
            extra.append(str(value))
    args = parse_args(*extra)
    victim = forest.Victim(args, setup=SETUP)
    kettle = forest.Kettle(args, victim.defs.batch_size, victim.defs.augmentations, victim.defs.mixing_method, setup=SETUP)
    if global_seed is not None:
        torch.manual_seed(global_seed)
        np.random.seed(global_seed)

    finals = []
    iterate = victim._iterate

    def recording_iterate(*iterate_args, **iterate_kwargs):
        result = iterate(*iterate_args, **iterate_kwargs)
        finals.append(copy.deepcopy(victim.model.state_dict()))
        return result

    victim._iterate = recording_iterate
    victim.validate(kettle, poison_for(kettle))
    return finals, victim, kettle


def assert_same_weights(left, right):
    for key in left:
        assert torch.equal(left[key], right[key]), key


def weights_differ(left, right):
    return any(not torch.equal(left[key], right[key]) for key in left)


def test_vruns_are_reproducible_and_distinct():
    first, victim, _ = run_validation(global_seed=1)
    second, _, _ = run_validation(global_seed=2)
    assert len(first) == 2
    for left, right in zip(first, second):
        assert_same_weights(left, right)
    assert weights_differ(first[0], first[1])
    runs = victim.validation_runs
    assert [run["run_index"] for run in runs] == [0, 1]
    assert runs[0]["seeds"] == derive_validation_run_seeds(0, 3, 0)
    assert runs[0]["seeds"] != runs[1]["seeds"]


def test_seeds_depend_on_vseed_and_poison_not_on_policy():
    base = derive_validation_run_seeds(0, 3, 0)
    assert base != derive_validation_run_seeds(1, 3, 0)
    assert base != derive_validation_run_seeds(0, 4, 0)
    changed, _, _ = run_validation(vseed=7)
    default, _, _ = run_validation()
    assert weights_differ(changed[0], default[0])


def test_modelkey_does_not_collapse_vruns():
    finals, victim, _ = run_validation(modelkey=11)
    assert weights_differ(finals[0], finals[1])
    assert victim.validation_runs[0]["seeds"] != victim.validation_runs[1]["seeds"]


def test_validation_frequency_does_not_shift_training_randomness():
    # With patience 5, plateau keeps the step size for 3 epochs, but validates every epoch.
    constant, _, _ = run_validation(scheduler="none")
    plateau, _, _ = run_validation(scheduler="reduce_on_plateau")
    for left, right in zip(constant, plateau):
        assert_same_weights(left, right)


def stored_runs(root, condition=None):
    metas = list(RunStore(root).iter_metas())
    if condition is not None:
        metas = [meta for meta in metas if meta["condition"] == condition]
    return sorted(metas, key=lambda meta: meta["run_index"])


def stored_steps(root, condition, run_index=0):
    meta = stored_runs(root, condition)[run_index]
    return np.load(RunStore(root).run_dir(meta["run_id"]) / "steps.npz")


def test_diagnostics_do_not_change_training(tmp_path):
    plain, _, _ = run_validation()
    measured, victim, _ = run_validation(
        data_root=tmp_path, diag_full_grad_every=1, track_step_lrs=True
    )
    for left, right in zip(plain, measured):
        assert_same_weights(left, right)
    assert victim.validation_runs[0]["run_id"]


def test_diagnostic_records_match_applied_steps(tmp_path):
    run_validation(data_root=tmp_path, name="constant", diag_full_grad_every=2)
    with stored_steps(tmp_path, "constant") as recorded:
        steps = 3 * 5
        assert len(recorded["applied_lr"]) == steps
        assert np.allclose(recorded["applied_lr"], 0.005)  # ConvNet lowers lr by 10
        assert set(np.unique(recorded["step_type"])) <= set(range(7))
        delta = recorded["phi_after"] - recorded["phi_before"]
        inner = recorded["inner_before"]
        wolfe = recorded["step_type"] == STEP_WOLFE
        assert (delta[wolfe] <= 1e-4 * inner[wolfe] + 1e-12).all()
        assert (inner[wolfe] < 0).all()
    meta = stored_runs(tmp_path, "constant")[0]
    assert "inner_adv_poison" in meta["full_gradients"][0]
    for record in meta["full_gradients"]:
        # Equal minibatches: the mean of their squared norms is at least the squared norm of their mean.
        assert record["minibatch_grad_sq_mean"] >= record["train_grad_norm"] ** 2 * (1 - 1e-5)
        assert record["minibatch_noise_norm"] >= 0 and record["minibatch_inner_adv_sd"] >= 0
    assert "git_commit" in meta and "git_dirty" in meta
    assert meta["environment"]["torch"] == torch.__version__
    assert (tmp_path / "poisons" / f"{meta['poison_sha']}.pt").exists()


def test_store_skips_finished_runs_and_keeps_changed_settings(tmp_path):
    run_validation(data_root=tmp_path, name="a")
    first = {meta["run_id"]: meta["created"] for meta in stored_runs(tmp_path)}
    assert len(first) == 2

    finals, victim, _ = run_validation(data_root=tmp_path, name="a")
    assert finals == []  # no training happened
    assert {meta["run_id"]: meta["created"] for meta in stored_runs(tmp_path)} == first
    assert [run["run_id"] for run in victim.validation_runs] == sorted(
        first, key=lambda run_id: [m["run_index"] for m in stored_runs(tmp_path) if m["run_id"] == run_id][0]
    )

    run_validation(data_root=tmp_path, name="a", lr=0.01)
    assert len(stored_runs(tmp_path)) == 4
    run_validation(data_root=tmp_path, name="a", run_revision="after-fix")
    assert len(stored_runs(tmp_path)) == 6
    # More runs of the same experiment reuse the stored ones.
    finals, _, _ = run_validation(data_root=tmp_path, name="a", vruns=3)
    assert len(finals) == 1
    assert len(stored_runs(tmp_path)) == 7


def test_code_version_comes_from_the_host_in_a_container(monkeypatch):
    monkeypatch.setenv("RUN_GIT_COMMIT", "abc123")
    monkeypatch.setenv("RUN_GIT_DIRTY", "0")
    assert code_version() == dict(git_commit="abc123", git_dirty=False)
    monkeypatch.setenv("RUN_GIT_DIRTY", "2")
    assert code_version() == dict(git_commit="abc123", git_dirty=True)


def test_interrupted_run_is_not_treated_as_finished(tmp_path):
    run_validation(data_root=tmp_path, name="a")
    meta = stored_runs(tmp_path)[0]
    (RunStore(tmp_path).run_dir(meta["run_id"]) / "meta.json").unlink()
    with pytest.raises(OSError):
        # The unfinished directory is never overwritten silently.
        run_validation(data_root=tmp_path, name="a")
    assert not list((tmp_path / "runs").glob(".*"))


def test_unpublished_run_directories_are_ignored(tmp_path):
    run_validation(data_root=tmp_path, name="a")
    store = RunStore(tmp_path)
    meta_path = store.run_dir(stored_runs(tmp_path)[0]["run_id"]) / "meta.json"
    leftover = tmp_path / "runs" / ".crashed"
    leftover.mkdir()
    (leftover / "meta.json").write_text(meta_path.read_text())
    assert len(stored_runs(tmp_path)) == 2


def test_replay_reproduces_a_scheduler_and_a_wolfe_run(tmp_path):
    original, _, _ = run_validation(scheduler="step", data_root=tmp_path, name="step")
    replayed, _, _ = run_validation(
        scheduler="none", data_root=tmp_path, name="replay", lr_replay_condition="step"
    )
    for left, right in zip(original, replayed):
        assert_same_weights(left, right)
    meta = stored_runs(tmp_path, "replay")[0]
    assert meta["replay_source"] == stored_runs(tmp_path, "step")[0]["run_id"]

    wolfe, _, _ = run_validation(
        wolfe=[0.9, 1e-4], linesearch_epoch=-1, data_root=tmp_path, name="wolfe"
    )
    replayed_wolfe, _, _ = run_validation(
        data_root=tmp_path, name="replay_wolfe", lr_replay_condition="wolfe"
    )
    for left, right in zip(wolfe, replayed_wolfe):
        for key in left:
            assert torch.allclose(left[key], right[key], rtol=1e-5, atol=1e-6), key


def test_default_wolfe_step_size_never_increases(tmp_path):
    run_validation(wolfe=[0.9, 1e-4], linesearch_epoch=-1, data_root=tmp_path, name="wolfe")
    with stored_steps(tmp_path, "wolfe") as recorded:
        step_sizes = recorded["applied_lr"]
    assert (np.diff(step_sizes) <= 1e-12).all()
    assert (step_sizes <= 0.005 + 1e-12).all()  # ConvNet lowers the constant lr by 10


def test_replay_modes():
    epochs = [0, 0, 0, 1, 1, 1]
    batches = [0, 1, 2, 0, 1, 2]
    sizes = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    shuffled = LearningRateReplay(epochs, batches, sizes, "epoch_shuffle", seed=4).step_sizes
    assert sorted(shuffled[:3]) == [1.0, 2.0, 3.0]
    assert sorted(shuffled[3:]) == [4.0, 5.0, 6.0]
    averaged = LearningRateReplay(epochs, batches, sizes, "epoch_mean").step_sizes
    assert averaged.tolist() == [2.0, 2.0, 2.0, 5.0, 5.0, 5.0]
    exact = LearningRateReplay(epochs, batches, sizes, "exact")
    assert exact.next_lr(0, 0) == 1.0
    with pytest.raises(ValueError):
        exact.next_lr(1, 0)


def test_replay_rejects_wolfe(tmp_path):
    run_validation(data_root=tmp_path, name="constant")
    with pytest.raises(ValueError):
        run_validation(data_root=tmp_path, lr_replay_condition="constant", wolfe=[0.9, 1e-4])
    with pytest.raises(FileNotFoundError):
        run_validation(data_root=tmp_path, name="missing", lr_replay_condition="unknown")


@pytest.mark.parametrize(
    "inner_before, delta, inner_after, move, expected",
    [
        (-1.0, -0.5, -0.1, 1.0, STEP_WOLFE),
        (-1.0, -0.9, -0.95, 1.0, STEP_TOO_SMALL),
        (-1.0, -1.1, -1.5, 1.0, STEP_NEGATIVE_CURVATURE),
        (-1.0, 0.2, 0.5, 1.0, STEP_OVERSHOOT),
        (1.0, 0.3, 1.0, 1.0, STEP_ASCENT_UP),
        (1.0, -0.3, -1.0, 1.0, STEP_ASCENT_DOWN),
        (0.0, 0.0, 0.0, 0.0, STEP_NO_MOVE),
    ],
)
def test_classify_step(inner_before, delta, inner_after, move, expected):
    assert classify_step(inner_before, delta, inner_after, move, 1e-4, 0.9) == expected


def test_summary_and_index(tmp_path):
    run_validation(data_root=tmp_path, name="a")
    run_validation(data_root=tmp_path, name="b", scheduler="step")
    rows, _ = summarize.load_runs(tmp_path)
    assert len(rows) == 4
    row = rows[0]
    fractions = sum(row[f"fraction_{name}"] for name in summarize.NAMES.values())
    assert fractions == pytest.approx(1.0)
    assert row["loss_change_steps"] + row["loss_change_between_steps"] == pytest.approx(row["loss_change_total"])
    comparisons = summarize.comparison_rows(rows, ["target_margin"])
    assert comparisons[0]["pairs"] == 1
    assert summarize.sign_flip_p_value([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]) == pytest.approx(2 / 64)
    assert summarize.sign_flip_p_value([0.0, 0.0]) == 1.0

    # The same condition under other settings must not be mixed in.
    run_validation(data_root=tmp_path, name="a", lr=0.01)
    with pytest.raises(ValueError):
        summarize.load_runs(tmp_path)
    assert len(summarize.load_runs(tmp_path, filters={"lr": "0.05"})[0]) == 4
    assert len(summarize.load_runs(tmp_path, filters={"lr": "0.05", "eps": "16", "net": "ConvNetBN"})[0]) == 4
    assert len(summarize.load_runs(tmp_path, filters={"vseed": "0"}, conditions={"b"})[0]) == 2

    path, count = build_run_index.build_index(tmp_path)
    assert count == 6
    with sqlite3.connect(path) as connection:
        found = connection.execute(
            'SELECT COUNT(*) FROM runs WHERE condition = "a" AND lr = 0.01 AND run_id IS NOT NULL'
        ).fetchone()[0]
    assert found == 2


def test_perturbation_comparison(tmp_path):
    run_validation(data_root=tmp_path, name="a", diag_save_final_params=True)
    run_validation(data_root=tmp_path, name="b", diag_save_final_params=True, scheduler="step")
    store = RunStore(tmp_path)
    left, right = compare.index_runs(store, "a"), compare.index_runs(store, "b")
    row = compare.compare_run(store, left[("3", 0)], right[("3", 0)])
    assert row["final_param_distance"] > 0
    assert row["first_order_perturbation"] > 0


def test_schedule_mass_matches_a_recorded_run(tmp_path):
    run_validation(data_root=tmp_path, name="cosine", scheduler="cosine")
    step_sizes, _ = masses.schedule_step_sizes("cosine", 0.005, 3, 8, train_size=40)
    with stored_steps(tmp_path, "cosine") as recorded:
        assert np.allclose(recorded["applied_lr"], step_sizes)


def test_unset_step_milestones_keep_existing_run_ids():
    from forest.run_store import identifying_config

    assert "step_milestones" not in identifying_config(parse_args())
    assert "lr_min" not in identifying_config(parse_args())
    assert identifying_config(parse_args("--step_milestones", "2"))["step_milestones"] == [2]


def test_step_milestones_set_when_the_rate_drops(tmp_path):
    run_validation(data_root=tmp_path, name="drop1", scheduler="step", step_milestones=1, vruns=1)
    run_validation(data_root=tmp_path, name="drop2", scheduler="step", step_milestones=2, vruns=1)
    for name, drop in (("drop1", 1), ("drop2", 2)):
        with stored_steps(tmp_path, name) as recorded:
            rates = [float(np.unique(recorded["applied_lr"][recorded["epoch"] == epoch])[0]) for epoch in range(3)]
        assert [rate / rates[0] for rate in rates] == pytest.approx(
            [1.0 if epoch < drop else 0.1 for epoch in range(3)]
        )


def test_lr_min_sets_the_final_rate_of_cosine_and_linear():
    from forest.victims.training import get_optimizers

    for scheduler in ("cosine", "linear"):
        args = parse_args("--scheduler", scheduler, "--lr_min", "0.001")
        victim = forest.Victim(args, setup=SETUP)
        optimizer, schedule = get_optimizers(victim.model, args, victim.defs)
        steps = max(50_000 // victim.defs.batch_size, 1) * victim.defs.epochs
        for _ in range(steps):
            optimizer.step()
            schedule.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.001, rel=1e-3)
