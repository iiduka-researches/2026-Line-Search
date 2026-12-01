"""Various utilities."""

import csv
import datetime
import hashlib
import json
import os
import random
import socket
from collections import defaultdict

import numpy as np
import torch

from .consts import NON_BLOCKING


CACHE_SUFFIXES = (".pt", ".pth")
PRETRAIN_CACHE_METADATA_KEYS = (
    "dataset",
    "net",
    "modelkey",
    "optimization",
    "batch_size",
    "lr",
    "optimizer",
    "clean_train_epochs",
    "clean_train_scheduler",
)

POISON_CACHE_METADATA_KEYS = (
    "dataset",
    "net",
    "recipe",
    "threatmodel",
    "scenario",
    "eps",
    "budget",
    "poisonkey",
    "modelkey",
    "targets",
    "target_criterion",
    "clean_train_epochs",
    "clean_train_scheduler",
    "attackoptim",
    "attackiter",
    "restarts",
    "tau",
    "loss",
)

CACHE_METADATA_KEYS = POISON_CACHE_METADATA_KEYS


def is_cache_file_path(path):
    """Return whether a path should be treated as a torch cache file."""
    return path is not None and str(path).lower().endswith(CACHE_SUFFIXES)


def ensure_parent_dir(path):
    """Create a file path's parent directory when one is present."""
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)


def build_cache_metadata(args, extra=None, keys=None):
    """Capture the run arguments that define cache compatibility."""
    selected_keys = CACHE_METADATA_KEYS if keys is None else keys
    metadata = {key: getattr(args, key, None) for key in selected_keys}
    if extra:
        metadata.update(extra)
    return _json_ready(metadata)


def build_pretrain_cache_metadata(args, extra=None):
    """Capture arguments that define a clean-training checkpoint."""
    return build_cache_metadata(args, extra=extra, keys=PRETRAIN_CACHE_METADATA_KEYS)


def build_poison_cache_metadata(args, extra=None):
    """Capture arguments that define a poison cache."""
    return build_cache_metadata(args, extra=extra, keys=POISON_CACHE_METADATA_KEYS)


def validate_cache_metadata(cache_metadata, expected_metadata, strict=True):
    """Check cache metadata against the current run."""
    mismatches = {}
    for key, expected in expected_metadata.items():
        cached = cache_metadata.get(key) if isinstance(cache_metadata, dict) else None
        if cached != expected:
            mismatches[key] = {"cached": cached, "expected": expected}
    if mismatches:
        message = f"Cache metadata mismatch: {mismatches}"
        if strict:
            raise ValueError(message)
        print(f"WARNING: {message}")
    return mismatches


def save_torch_cache(path, payload, overwrite=False):
    """Save a torch cache file with overwrite protection."""
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(
            f"Cache file already exists: {path}. Use --overwrite_cache to replace it."
        )
    ensure_parent_dir(path)
    torch.save(payload, path)


def system_startup(args=None, defs=None):
    """Decide and print GPU / CPU / hostname info."""
    device = (
        torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    )
    setup = dict(device=device, dtype=torch.float, non_blocking=NON_BLOCKING)
    print("Currently evaluating -------------------------------:")
    print(datetime.datetime.now().strftime("%A, %d. %B %Y %I:%M%p"))
    if args is not None:
        print(args)
    if defs is not None:
        print(repr(defs))
    print(
        f"CPUs: {torch.get_num_threads()}, GPUs: {torch.cuda.device_count()} on {socket.gethostname()}."
    )

    if torch.cuda.is_available():
        print(f"GPU : {torch.cuda.get_device_name(device=device)}")

    return setup


def average_dicts(running_stats):
    """Average entries in a list of dictionaries."""
    average_stats = defaultdict(list)
    for stat in running_stats[0]:
        if isinstance(running_stats[0][stat], list):
            # Per-step/per-batch stats (e.g. Wolfe line search, scheduler LR) can
            # have data-dependent lengths that differ across vruns. Average only
            # over the indices present in every run to avoid an IndexError.
            min_len = min(len(stat_dict[stat]) for stat_dict in running_stats)
            for i in range(min_len):
                average_stats[stat].append(
                    np.mean([stat_dict[stat][i] for stat_dict in running_stats])
                )
        else:
            average_stats[stat] = np.mean(
                [stat_dict[stat] for stat_dict in running_stats]
            )
    return average_stats


"""Misc."""


def _gradient_matching(poison_grad, target_grad):
    """Compute the blind passenger loss term."""
    matching = 0
    poison_norm = 0
    target_norm = 0

    for pgrad, tgrad in zip(poison_grad, target_grad):
        matching -= (tgrad * pgrad).sum()
        poison_norm += pgrad.pow(2).sum()
        target_norm += tgrad.pow(2).sum()

    matching = matching / poison_norm.sqrt() / target_norm.sqrt()

    return matching


def bypass_last_layer(model):
    """Hacky way of separating features and classification head for many models.

    Patch this function if problems appear.
    """
    layer_cake = list(model.children())
    last_layer = layer_cake[-1]
    headless_model = torch.nn.Sequential(
        *(layer_cake[:-1]), torch.nn.Flatten()
    )  # this works most of the time all of the time :<
    return headless_model, last_layer


def cw_loss(outputs, intended_classes, clamp=-100):
    """Carlini-Wagner loss for brewing [Liam's version]."""
    top_logits, _ = torch.max(outputs, 1)
    intended_logits = torch.stack(
        [outputs[i, intended_classes[i]] for i in range(outputs.shape[0])]
    )
    difference = torch.clamp(top_logits - intended_logits, min=clamp)
    return torch.mean(difference)


def _label_to_onehot(target, num_classes=100):
    target = torch.unsqueeze(target, 1)
    onehot_target = torch.zeros(target.shape[0], num_classes, device=target.device)
    onehot_target.scatter_(1, target, 1)
    return onehot_target


def cw_loss2(outputs, intended_classes, confidence=0, clamp=-100):
    """CW variant 2. This is assert-level equivalent."""
    one_hot_labels = _label_to_onehot(intended_classes, num_classes=outputs.shape[1])
    target_logit = (outputs * one_hot_labels).sum(dim=1)
    second_logit, _ = (outputs - outputs * one_hot_labels).max(dim=1)
    cw_indiv = torch.clamp(second_logit - target_logit + confidence, min=clamp)
    return cw_indiv.mean()


def save_to_table(out_dir, name, dryrun, **kwargs):
    """Save keys to .csv files."""
    # Check for file
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    fname = os.path.join(out_dir, f"table_{name}.csv")
    fieldnames = list(kwargs.keys())

    # Read or write header
    rows = []
    try:
        with open(fname, "r") as f:
            reader = csv.DictReader(f, delimiter="\t")
            header = reader.fieldnames or []
            rows = list(reader)
    except Exception as e:
        header = []
        if not dryrun:
            print("Creating a new .csv table...")
            with open(fname, "w") as f:
                writer = csv.DictWriter(f, delimiter="\t", fieldnames=fieldnames)
                writer.writeheader()
        else:
            print(f"Would create new .csv table {fname}.")

    if header:
        missing_fields = [field for field in fieldnames if field not in header]
        if missing_fields:
            fieldnames = header + missing_fields
            if not dryrun:
                with open(fname, "w") as f:
                    writer = csv.DictWriter(
                        f, delimiter="\t", fieldnames=fieldnames, extrasaction="ignore"
                    )
                    writer.writeheader()
                    writer.writerows(rows)
                print(f"Updated table schema in {fname}.")
            else:
                print(f"Would update table schema in {fname}.")

    if not dryrun:
        # Add row for this experiment
        with open(fname, "a") as f:
            writer = csv.DictWriter(
                f, delimiter="\t", fieldnames=fieldnames, extrasaction="ignore"
            )
            writer.writerow(kwargs)
        print("\nResults saved to " + fname + ".")
    else:
        print(f"Would save results to {fname}.")


def _json_ready(value):
    """Convert run statistics to values accepted by json.dump."""
    if isinstance(value, defaultdict):
        value = dict(value)
    if isinstance(value, dict):
        return {str(key): _json_ready(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    return value


def save_run_stats(kettle, results, args, defs, modelkey, extra_stats=dict()):
    """Write full per-epoch statistics for trajectory and cost analysis."""
    if args.stats_path is None:
        return

    class_names = kettle.trainset.classes
    stats_clean, stats_rerun, stats_results = results
    payload = dict(
        metadata=dict(
            created=datetime.datetime.now().isoformat(timespec="seconds"),
            dataset=args.dataset,
            budget=args.budget,
            eps=args.eps,
            target=(
                class_names[kettle.poison_setup["target_class"]]
                if kettle.poison_setup["target_class"] is not None
                else "Several"
            ),
            goal=", ".join([class_names[i] for i in kettle.poison_setup["intended_class"]]),
            poison=(
                class_names[kettle.poison_setup["poison_class"]]
                if kettle.poison_setup["poison_class"] is not None
                else "All"
            ),
            poisonkey=kettle.init_seed,
            modelkey=modelkey,
            net=",".join(args.net),
            vnet=",".join(args.vnet) if args.vnet is not None else "",
            defs=defs.asdict() if hasattr(defs, "asdict") else defs,
            args=args.__dict__,
            extra_stats=extra_stats,
        ),
        stats=dict(
            clean=stats_clean,
            rerun=stats_rerun,
            reinit=stats_results,
        ),
    )
    payload = _json_ready(payload)

    stats_path = args.stats_path
    if stats_path.endswith(".jsonl"):
        dirname = os.path.dirname(stats_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(stats_path, "a") as f:
            f.write(json.dumps(payload, sort_keys=True) + "\n")
        print(f"Run stats appended to {stats_path}.")
        return

    if stats_path.endswith(".json"):
        dirname = os.path.dirname(stats_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        output_path = stats_path
    else:
        os.makedirs(stats_path, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        safe_net = "_".join(args.net).replace("/", "-")
        safe_dataset = str(args.dataset).replace("/", "-")
        output_path = os.path.join(
            stats_path,
            f"stats_{safe_net}_{safe_dataset}_poisonkey-{kettle.init_seed}_modelkey-{modelkey}_{timestamp}.json",
        )

    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    print(f"Run stats saved to {output_path}.")


def record_results(
    kettle, brewed_loss, results, args, defs, modelkey, extra_stats=dict()
):
    """Save output to a csv table."""
    class_names = kettle.trainset.classes
    stats_clean, stats_rerun, stats_results = results

    def _maybe(stats, param, mean=False):
        """Retrieve stat if it was recorded. Return empty string otherwise."""
        if stats is not None:
            if param in stats and len(stats[param]) > 0:
                if mean:
                    return np.mean(stats[param])
                else:
                    return stats[param][-1]

        return ""

    def _maybe_extreme(stats, param, reducer):
        """Retrieve a min/max style stat if it was recorded."""
        if stats is not None:
            if param in stats and len(stats[param]) > 0:
                return reducer(stats[param])

        return ""

    save_to_table(
        args.table_path,
        f'{"_".join(args.net)}_{args.threatmodel}_{args.scenario}_{args.name}',
        args.dryrun,
        budget=args.budget,
        eps=args.eps,
        target=(
            class_names[kettle.poison_setup["target_class"]]
            if kettle.poison_setup["target_class"] is not None
            else "Several"
        ),
        goal=", ".join([class_names[i] for i in kettle.poison_setup["intended_class"]]),
        poison=(
            class_names[kettle.poison_setup["poison_class"]]
            if kettle.poison_setup["poison_class"] is not None
            else "All"
        ),
        target_loss_reinit=_maybe(stats_results, "target_losses"),
        target_acc_reinit=_maybe(stats_results, "target_accs"),
        target_loss_rerun=_maybe(stats_rerun, "target_losses"),
        target_acc_rerun=_maybe(stats_rerun, "target_accs"),
        brewed_loss=brewed_loss,
        optim=args.attackoptim,
        iter=args.attackiter,
        loss=args.loss,
        tau=args.tau,
        centreg=args.centreg,
        normreg=args.normreg,
        repel=args.repel,
        init=args.init,
        pbatch=args.pbatch,
        ens=args.ensemble,
        vruns=args.vruns,
        pshuffle=args.pshuffle,
        paugment=args.paugment,
        step=args.step,
        full_data=args.full_data,
        stagger=args.stagger,
        maxepoch=args.max_epoch,
        nadapt=args.nadapt,
        data_aug=defs.augmentations,
        epochs=defs.epochs,
        lr=defs.lr,
        scheduler=defs.scheduler,
        poison_loss=args.target_criterion,
        restarts=args.restarts,
        step_decay=args.scheduling,
        ablation=args.ablation,
        benchmark_idx=args.benchmark_idx,
        target_mloss_reinit=_maybe(stats_results, "target_losses", mean=True),
        target_macc_reinit=_maybe(stats_results, "target_accs", mean=True),
        target_mloss_rerun=_maybe(stats_rerun, "target_losses", mean=True),
        target_macc_rerun=_maybe(stats_rerun, "target_accs", mean=True),
        target_clean_loss_reinit=_maybe(stats_results, "target_losses_clean"),
        target_clean_acc_reinit=_maybe(stats_results, "target_accs_clean"),
        target_clean_loss_rerun=_maybe(stats_rerun, "target_losses_clean"),
        target_clean_acc_rerun=_maybe(stats_rerun, "target_accs_clean"),
        wolfe_alpha_reinit=_maybe(stats_results, "wolfe_alpha"),
        wolfe_satisfied_rate_reinit=_maybe(stats_results, "wolfe_satisfied_rate", mean=True),
        wolfe_armijo_rate_reinit=_maybe(stats_results, "wolfe_armijo_rate", mean=True),
        wolfe_curvature_rate_reinit=_maybe(stats_results, "wolfe_curvature_rate", mean=True),
        wolfe_slope0_negative_rate_reinit=_maybe(stats_results, "wolfe_slope0_negative_rate", mean=True),
        wolfe_backtracking_steps_reinit=_maybe(stats_results, "wolfe_backtracking_steps", mean=True),
        wolfe_previous_lr_fallback_rate_reinit=_maybe(
            stats_results, "wolfe_previous_lr_fallback_rate", mean=True
        ),
        wolfe_dot_condition_satisfied_rate_reinit=_maybe(
            stats_results, "wolfe_dot_condition_satisfied_rate", mean=True
        ),
        wolfe_dot_condition_rate_reinit=_maybe(
            stats_results, "wolfe_dot_condition_rate", mean=True
        ),
        wolfe_armijo_given_dot_rate_reinit=_maybe(
            stats_results, "wolfe_armijo_given_dot_rate", mean=True
        ),
        wolfe_curvature_given_dot_armijo_rate_reinit=_maybe(
            stats_results, "wolfe_curvature_given_dot_armijo_rate", mean=True
        ),
        wolfe_new_lr_found_rate_reinit=_maybe(
            stats_results, "wolfe_new_lr_found_rate", mean=True
        ),
        wolfe_update_lr_min_reinit=_maybe_extreme(
            stats_results, "wolfe_update_lr_min", np.min
        ),
        wolfe_update_lr_max_reinit=_maybe_extreme(
            stats_results, "wolfe_update_lr_max", np.max
        ),
        wolfe_adv_evaluations_reinit=_maybe(stats_results, "wolfe_adv_evaluations", mean=True),
        wolfe_gradient_evaluations_reinit=_maybe(stats_results, "wolfe_gradient_evaluations", mean=True),
        wolfe_l_adv_reinit=_maybe(stats_results, "wolfe_l_adv"),
        wolfe_l_adv_before_temperature_reinit=_maybe(
            stats_results, "wolfe_l_adv_before_temperature"
        ),
        wolfe_l_adv_after_temperature_reinit=_maybe(
            stats_results, "wolfe_l_adv_after_temperature"
        ),
        wolfe_l_adv_temperature_delta_reinit=_maybe(
            stats_results, "wolfe_l_adv_temperature_delta"
        ),
        wolfe_l_n_reinit=_maybe(stats_results, "wolfe_l_n"),
        wolfe_slope0_reinit=_maybe(stats_results, "wolfe_slope0"),
        wolfe_slope_new_reinit=_maybe(stats_results, "wolfe_slope_new"),
        **extra_stats,
        train_loss_reinit=_maybe(stats_results, "train_losses"),
        val_loss_reinit=_maybe(stats_results, "valid_losses"),
        train_acc_reinit=_maybe(stats_results, "train_accs"),
        val_acc_reinit=_maybe(stats_results, "valid_accs"),
        train_loss_rerun=_maybe(stats_rerun, "train_losses"),
        val_loss_rerun=_maybe(stats_rerun, "valid_losses"),
        train_acc_rerun=_maybe(stats_rerun, "train_accs"),
        val_acc_rerun=_maybe(stats_rerun, "valid_accs"),
        train_loss_clean=_maybe(stats_clean, "train_losses"),
        val_loss_clean=_maybe(stats_clean, "valid_losses"),
        train_acc_clean=_maybe(stats_clean, "train_accs"),
        val_acc_clean=_maybe(stats_clean, "valid_accs"),
        poisonkey=kettle.init_seed,
        modelkey=modelkey,
        net=",".join(args.net),
        vnet=",".join(args.vnet) if args.vnet is not None else "",
        **{f"ARG_{key}": val for key, val in args.__dict__.items()},
        val_acc_base_clean=_maybe(stats_clean, "valid_accs_base"),
        val_acc_target_clean=_maybe(stats_clean, "valid_accs_target"),
        val_acc_base_rerun=_maybe(stats_rerun, "valid_accs_base"),
        val_acc_target_rerun=_maybe(stats_rerun, "valid_accs_target"),
        val_acc_base_reinit=_maybe(stats_results, "valid_accs_base"),
        val_acc_target_reinit=_maybe(stats_results, "valid_accs_target"),
    )


def automl_bridge(kettle, poison_delta, name, mode="poison-upload", dryrun=False):
    """Transfer data to autoML code. Lazy init due to additional libraries."""
    from .gcloud import automl_interface

    """Send data to autoML."""
    setup = dict(
        uid=name,
        project_id="YOUR-PROJECT-ID",
        multilabel=False,
        format=".png",
        bucketname="YOUR-BUCKET-NAME",
        display_name=name,
        dataset_id=None,
        model_id=None,
        ntrial=1,
        mode=mode,
        base_dataset=(
            "ImageNet" if kettle.args.dataset == "ImageNet1k" else kettle.args.dataset
        ),
        dryrun=dryrun,
    )
    automl_interface(setup, kettle, poison_delta)


def set_random_seed(seed=233):
    """233 = 144 + 89 is my favorite number."""
    torch.manual_seed(seed + 1)
    torch.cuda.manual_seed(seed + 2)
    torch.cuda.manual_seed_all(seed + 3)
    np.random.seed(seed + 4)
    torch.cuda.manual_seed_all(seed + 5)
    random.seed(seed + 6)


def set_deterministic():
    """Switch pytorch into a deterministic computation mode.

    CUBLAS_WORKSPACE_CONFIG has to be set before the first CUDA operation.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def derive_seed(*parts):
    """Derive a stable seed from labels; independent of the interpreter's hash salt."""
    key = "|".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % (2**31 - 16)


def derive_validation_run_seeds(base_seed, poisonkey, run_index):
    """Return the seeds of one validation run.

    The learning-rate policy is deliberately not part of the key: the same run of the
    same poison starts from the same weights and sees the same minibatches and
    augmentations under every policy, so policies can be compared run by run.
    """
    return dict(
        model=derive_seed(base_seed, poisonkey, run_index, "model"),
        data=derive_seed(base_seed, poisonkey, run_index, "data"),
        augment=derive_seed(base_seed, poisonkey, run_index, "augment"),
        rest=derive_seed(base_seed, poisonkey, run_index, "rest"),
    )
