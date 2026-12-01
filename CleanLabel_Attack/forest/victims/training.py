"""Repeatable code parts concerning optimization and training schedules."""

from collections import defaultdict

import torch
import torch.nn.functional as F

from ..consts import BENCHMARK, NON_BLOCKING
from .batched_attacks import construct_attack
from .diagnostics import target_margin
from .friendly_noise import (
    build_friendly_loader,
    clamp_to_normalized_bounds,
    friendly_defense_active,
    generate_friendly_noise,
    get_friendly_noise_for_batch,
    normalized_input_bounds,
    sample_random_noise,
)
from .utils import print_and_save_stats

from .wolfe import (
    _append_wolfe_epoch_stats,
    _bounded_wolfe_alpha,
    _fallback_learning_rate,
    _log_wolfe_epoch_condition_rates,
    _optimizer_lrs,
    _set_optimizer_lrs,
    _set_param_grads,
    renewal_wolfecondition_stepsize,
)

torch.backends.cudnn.benchmark = BENCHMARK


def _mu_montecarlo(kettle, model, optimizer, loss_fn, poison_delta, defs, epoch, scheduler_lr):
    """Estimate mu(theta) = E[cos^2(theta) 1_S | theta] at the current, fixed parameters.

    Draws --diag_mu_batches minibatches with their own generators (the global random state is saved and
    restored, and the searches work on copies of the model), builds each one as training does (poison,
    augmentation), and runs every rule of --diag_mu_rules along the update direction d of the optimizer
    without stepping. Returns one record with per-minibatch values.
    """
    import random as _random

    import numpy as _np

    args = kettle.args
    batches = int(args.diag_mu_batches or 128)
    rules = list(args.diag_mu_rules or ["W", "AB", "AW", "BW"])
    lr = float(scheduler_lr)
    fine = dict(grow_factor=1.25, shrink_factor=0.8)
    specs = {
        "W": ("weak", dict(fine, max_alpha_factor=1e4, min_alpha_factor=1e-4)),
        "AB": ("armijo", dict(bounds=(1e-8, lr), armijo_delta=0.5, ratio_r=0.01)),
        "AW": ("armijo_bounded", dict(bounds=(lr / 10, lr), armijo_delta=0.5, ratio_r=0.01)),
        "BW": ("weak", dict(fine, bounds=(lr / 10, lr))),
    }
    device = kettle.setup["device"]
    saved = (
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        _np.random.get_state(),
        _random.getstate(),
    )
    record = dict(
        epoch=int(epoch), lr=lr, batches=0, a=[], cos=[], cos_raw=[], adv_norm=[], d_norm=[], adv_loss=[],
        accept={r: [] for r in rules}, alpha={r: [] for r in rules}, evals={r: [] for r in rules},
    )
    try:
        loader = torch.utils.data.DataLoader(
            kettle.trainset,
            batch_size=defs.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(1_000_003 * (int(epoch) + 1) + 17),
        )
        augment_generator = torch.Generator(device=device).manual_seed(7_000_001 + int(epoch))
        adv_x = torch.stack([data[0] for data in kettle.targetset]).to(**kettle.setup)
        adv_y = torch.tensor(kettle.poison_setup["intended_class"], device=device, dtype=torch.long)
        params = [p for p in model.parameters() if p.requires_grad]
        direction_fn = _sgd_update_direction_fn(optimizer, params)
        c2, c1 = args.wolfe if args.wolfe else (0.9, 1e-4)
        for index, (inputs, labels, ids) in enumerate(loader):
            if index >= batches:
                break
            inputs = inputs.to(**kettle.setup)
            labels = labels.to(dtype=torch.long, device=device)
            if poison_delta is not None:
                poison_slices, batch_positions = kettle.lookup_poison_indices(ids)
                if len(batch_positions) > 0:
                    inputs[batch_positions] += poison_delta[poison_slices].to(**kettle.setup)
            if defs.augmentations:
                randgen = torch.rand(
                    inputs.shape[0], 4, device=device, dtype=inputs.dtype, generator=augment_generator
                )
                inputs = kettle.augment(inputs, randgen=randgen)
            for position, rule in enumerate(rules):
                name, settings = specs[rule]
                _, _, stats = renewal_wolfecondition_stepsize(
                    model=model,
                    loss_fn=loss_fn,
                    base_alpha=lr,
                    train_batch=(inputs, labels),
                    adv_batch=(adv_x, adv_y),
                    c1=c1,
                    c2=c2,
                    rho=args.wolfe_rho,
                    max_iters=200,
                    return_stats=True,
                    direction_fn=direction_fn,
                    rule=name,
                    rule_settings=dict(settings),
                    adv_eval=bool(getattr(args, "wolfe_adv_eval", None)),
                )
                if position == 0:
                    record["a"].append(-float(stats["adv_slope0"]))
                    record["cos"].append(float(stats.get("direction_cos") or 0.0))
                    record["cos_raw"].append(float(stats.get("grad_cos_sim") or 0.0))
                    record["adv_norm"].append(float(stats.get("grad_adv_norm") or 0.0))
                    record["d_norm"].append(float(stats.get("direction_norm") or 0.0))
                    record["adv_loss"].append(float(stats.get("adv_loss") or 0.0))
                accepted = bool(stats.get("satisfied", False)) and not bool(stats.get("previous_lr_fallback", False))
                record["accept"][rule].append(accepted)
                record["alpha"][rule].append(float(stats["final_alpha"]) if accepted else None)
                record["evals"][rule].append(int(stats.get("rule_evaluations", 0)))
            record["batches"] += 1
    finally:
        torch.set_rng_state(saved[0])
        if saved[1] is not None:
            torch.cuda.set_rng_state_all(saved[1])
        _np.random.set_state(saved[2])
        _random.setstate(saved[3])
    return record


def _wolfe_search_settings(args):
    """Search settings; unset options keep the original search (x2 / halving within [0.01, 32] x start)."""
    settings = {}
    for arg, key in (
        ("wolfe_grow_factor", "grow_factor"),
        ("wolfe_shrink_factor", "shrink_factor"),
        ("wolfe_max_alpha_factor", "max_alpha_factor"),
        ("wolfe_min_alpha_factor", "min_alpha_factor"),
    ):
        value = getattr(args, arg, None)
        if value is not None:
            settings[key] = float(value)
    if getattr(args, "wolfe_geometric_bisection", None):
        settings["geometric_bisection"] = True
    rule = getattr(args, "wolfe_rule", None)
    if rule is not None:
        rule_settings = {}
        for key in ("grow_factor", "shrink_factor", "max_alpha_factor", "min_alpha_factor"):
            if key in settings:
                rule_settings[key] = settings.pop(key)
        settings.pop("geometric_bisection", None)
        for arg, key in (("goldstein_c", "goldstein_c"), ("armijo_delta", "armijo_delta"), ("wolfe_ratio_r", "ratio_r")):
            value = getattr(args, arg, None)
            if value is not None:
                rule_settings[key] = float(value)
        if getattr(args, "wolfe_bounds", None) is not None:
            rule_settings["bounds"] = tuple(float(x) for x in args.wolfe_bounds)
        settings["rule"] = rule
        settings["rule_settings"] = rule_settings
    return settings


def _sgd_update_direction_fn(optimizer, params):
    """Return grads -> d_k, the update torch.optim.SGD applies per unit learning rate on this step.

    Follows torch.optim.SGD: weight decay is added to the gradient, the momentum buffer is updated
    (cloned on the first step), and Nesterov adds momentum times the new buffer. The buffer update does
    not depend on the learning rate, so d_k is fixed before the step size is chosen.
    """
    if not isinstance(optimizer, torch.optim.SGD):
        raise ValueError("--wolfe_fallback schedule supports torch.optim.SGD only.")
    group_of = {}
    for group in optimizer.param_groups:
        for param in group["params"]:
            group_of[id(param)] = group

    def direction(grads):
        out = []
        for param, grad in zip(params, grads):
            group = group_of[id(param)]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            dampening = group["dampening"]
            d_p = grad.detach()
            if weight_decay != 0:
                d_p = d_p.add(param.detach(), alpha=weight_decay)
            if momentum != 0:
                buf = optimizer.state.get(param, {}).get("momentum_buffer")
                if buf is None:
                    buf_new = d_p.clone()
                else:
                    buf_new = buf.detach().mul(momentum).add(d_p, alpha=1 - dampening)
                d_p = d_p.add(buf_new, alpha=momentum) if group["nesterov"] else buf_new
            out.append(d_p)
        return out

    return direction


def target_batch(kettle):
    device = kettle.setup["device"]
    target_images = torch.stack([data[0] for data in kettle.targetset]).to(**kettle.setup)
    intended_class = kettle.poison_setup["intended_class"]
    intended_labels = torch.tensor(intended_class, device=device, dtype=torch.long)
    return target_images, intended_labels


def _restore_module_modes(model, module_modes):
    for module, training in module_modes:
        module.train(training)


def check_cosine_similarity_from_train_grads(kettle, model, loss_fn, params):
    active_params = [p for p in params if p.grad is not None]
    if not active_params or len(kettle.targetset) == 0:
        return None

    grads_normal_flat = torch.cat([p.grad.detach().flatten() for p in active_params])
    module_modes = [(module, module.training) for module in model.modules()]
    model.eval()
    target_images, intended_labels = target_batch(kettle)
    try:
        fx_target = loss_fn(model(target_images), intended_labels)
    finally:
        _restore_module_modes(model, module_modes)
    grads_target = torch.autograd.grad(
        fx_target,
        active_params,
        retain_graph=False,
        create_graph=False,
        allow_unused=True,
    )
    grads_target_flat = torch.cat(
        [
            (grad.detach() if grad is not None else torch.zeros_like(param)).flatten()
            for param, grad in zip(active_params, grads_target)
        ]
    )

    cos_sim = F.cosine_similarity(grads_normal_flat, grads_target_flat, dim=0)
    grad_norm_train = torch.linalg.vector_norm(grads_normal_flat).item()
    grad_norm_target = torch.linalg.vector_norm(grads_target_flat).item()
    dot_product = torch.dot(grads_normal_flat, grads_target_flat).item()
    return {
        "cos_sim": cos_sim.item(),
        "grad_norm_train": grad_norm_train,
        "grad_norm_target": grad_norm_target,
        "dot_product": dot_product,
    }


def run_step(
    kettle,
    poison_delta,
    epoch,
    stats,
    model,
    defs,
    optimizer,
    scheduler,
    loss_fn,
    pretraining_phase=False,
):

    epoch_loss, total_preds, correct_preds = 0, 0, 0
    ave_cos = 0
    positive_cosine_batches = 0
    ranks = []
    if pretraining_phase:
        train_loader = kettle.pretrainloader
        valid_loader = kettle.validloader
    else:
        if kettle.args.ablation < 1.0:
            # run ablation on a subset of the training set
            train_loader = kettle.partialloader
        else:
            train_loader = kettle.trainloader
        valid_loader = kettle.validloader
    noise_types = tuple(getattr(kettle.args, "friendly_noise_type", []) or [])
    friendly_enabled = friendly_defense_active(
        kettle.args, defs, poison_delta, pretraining_phase
    )
    friendly_state = None
    if friendly_enabled:
        friendly_state = getattr(kettle, "_friendly_state", None)
        if epoch == 0 or friendly_state is None:
            lower, upper = normalized_input_bounds(kettle.dm, kettle.ds)
            friendly_state = dict(
                bank=None,
                loader=build_friendly_loader(train_loader.dataset, defs.batch_size),
                lower=lower,
                upper=upper,
                announced=False,
            )
            kettle._friendly_state = friendly_state

        if not friendly_state["announced"]:
            joined = ", ".join(noise_types) if noise_types else "(none)"
            print(f"[FriendlyNoise] Enabled with noise types: {joined}")
            friendly_state["announced"] = True

        if (
            "friendly" in noise_types
            and epoch >= kettle.args.friendly_begin_epoch
            and friendly_state["bank"] is None
        ):
            friendly_state["bank"] = generate_friendly_noise(
                model,
                friendly_state["loader"],
                kettle.setup,
                friendly_epochs=kettle.args.friendly_epochs,
                friendly_lr=kettle.args.friendly_lr,
                friendly_mu=kettle.args.friendly_mu,
                friendly_clamp=kettle.args.friendly_clamp,
                friendly_noise_eps=kettle.args.friendly_noise_eps,
                friendly_loss=kettle.args.friendly_loss,
                dm=kettle.dm,
                ds=kettle.ds,
                dryrun=kettle.args.dryrun,
            )
            if friendly_state["bank"].noise.numel() > 0:
                noise_stats = friendly_state["bank"].noise.float()
                print(
                    "[FriendlyNoise] Generated at epoch "
                    f"{epoch}: max={noise_stats.max().item():.5f} "
                    f"min={noise_stats.min().item():.5f} "
                    f"mean_abs={noise_stats.abs().mean().item():.5f}"
                )
            else:
                print(f"[FriendlyNoise] Empty noise bank generated at epoch {epoch}.")

    if "adversarial" in defs.novel_defense["type"]:
        attacker = construct_attack(
            defs.novel_defense,
            model,
            loss_fn,
            kettle.dm,
            kettle.ds,
            tau=kettle.args.tau,
            init="randn",
            optim="signAdam",
            num_classes=len(kettle.trainset.classes),
            setup=kettle.setup,
        )
    scheduler_lrs = _optimizer_lrs(optimizer)
    scheduler_lr = scheduler_lrs[0]
    wolfe_epoch_active = (epoch > kettle.args.linesearch_epoch) and kettle.args.wolfe
    fallback_mode = getattr(kettle.args, "wolfe_fallback", None) == "schedule"
    if fallback_mode and wolfe_epoch_active and getattr(kettle, "_wolfe_last_epoch", None) == epoch - 1:
        # Warm start from the last accepted Wolfe step, independent of the schedule and the fallback.
        current_lr = getattr(kettle, "_wolfe_success_alpha", None) or scheduler_lr
    elif wolfe_epoch_active and getattr(kettle, "_wolfe_last_epoch", None) == epoch - 1:
        current_lr = getattr(kettle, "_wolfe_last_alpha", scheduler_lr)
        # The warm-started Wolfe step size is decoupled from the base LR schedule.
        # If the base LR was reduced between epochs (e.g. ReduceLROnPlateau fired,
        # or step/cosine decay), scale the warm-start by the same ratio so the line
        # search starts consistent with the new base instead of a stale step size.
        prev_base = getattr(kettle, "_wolfe_last_scheduler_lr", None)
        if prev_base is not None and prev_base > 0 and scheduler_lr < prev_base:
            current_lr *= scheduler_lr / prev_base
    else:
        current_lr = scheduler_lr
        # A new run, or the search has not started yet: restart the fallback index j and the warm start.
        kettle._wolfe_fallback_j = 0
        kettle._wolfe_fallback_beta = None
        kettle._wolfe_success_alpha = None
        kettle._wolfe_previous_alpha = None
    if current_lr <= 0:
        current_lr = scheduler_lr
    kettle._wolfe_last_scheduler_lr = scheduler_lr
    freeze_epoch = getattr(kettle.args, "bn_freeze_epoch", None)
    if freeze_epoch is not None and not pretraining_phase:
        # From this epoch on the BatchNorm running statistics stay fixed (momentum 0); training still normalizes
        # with batch statistics. Eval-mode L_adv is then a fixed function of the parameters.
        frozen = epoch >= int(freeze_epoch)
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                if not hasattr(module, "_momentum_before_freeze"):
                    module._momentum_before_freeze = module.momentum
                module.momentum = 0.0 if frozen else module._momentum_before_freeze
    mu_epochs = getattr(kettle.args, "diag_mu_epochs", None)
    diagnostics_store = getattr(kettle, "step_diagnostics", None)
    if mu_epochs and epoch in mu_epochs and diagnostics_store is not None and not pretraining_phase:
        diagnostics_store.mu_records.append(
            _mu_montecarlo(kettle, model, optimizer, loss_fn, poison_delta, defs, epoch, scheduler_lr)
        )
    wolfe_batch_stats = []
    cosine_batches = 0
    track_step_lrs = (
        getattr(kettle.args, "track_step_lrs", False)
        or getattr(kettle.args, "track_alignment", False)
    )

    def record_alignment_value(value):
        nonlocal ave_cos, cosine_batches, positive_cosine_batches
        if value is None:
            return
        ave_cos += float(value)
        cosine_batches += 1
        if float(value) > 0:
            positive_cosine_batches += 1

    def record_step_metrics(metrics, batch_idx):
        if metrics is None:
            return
        stats["step_grad_norm_train"].append(float(metrics["grad_norm_train"]))
        stats["step_grad_norm_target"].append(float(metrics["grad_norm_target"]))
        stats["step_cos_sim"].append(float(metrics["cos_sim"]))
        stats["step_dot_product"].append(float(metrics["dot_product"]))
        stats["step_epoch_idx"].append(epoch)
        stats["step_batch_idx"].append(batch_idx)
        record_alignment_value(metrics["cos_sim"])

    def record_step_learning_rate(
        batch_idx, step_lr, scheduler_lr, wolfe_active, step_skipped
    ):
        if not track_step_lrs:
            return
        stats["step_learning_rates"].append(float(step_lr))
        stats["step_scheduler_lrs"].append(float(scheduler_lr))
        stats["step_lr_epoch_idx"].append(epoch)
        stats["step_lr_batch_idx"].append(batch_idx)
        stats["step_lr_step_idx"].append(len(stats["step_learning_rates"]) - 1)
        stats["step_lr_wolfe_active"].append(int(bool(wolfe_active)))
        stats["step_lr_step_skipped"].append(int(bool(step_skipped)))

    diagnostics = getattr(kettle, "step_diagnostics", None)
    lr_replay = getattr(kettle, "lr_replay", None)

    # Compute flag to activate defenses:
    # Here we are writing these conditions out explicitely:
    if poison_delta is None:  # this is the case if the training set is clean
        if defs.adaptive_attack:
            activate_defenses = True
        else:
            activate_defenses = False
    else:  # this is a poisoned training set
        if defs.defend_features_only:
            activate_defenses = False
        else:
            activate_defenses = True

    for batch, (inputs, labels, ids) in enumerate(train_loader):
        # Prep Mini-Batch
        optimizer.zero_grad()

        # Transfer to GPU
        inputs = inputs.to(**kettle.setup)
        labels = labels.to(
            dtype=torch.long, device=kettle.setup["device"], non_blocking=NON_BLOCKING
        )

        # #### Add poison pattern to data #### #
        if poison_delta is not None:
            poison_slices, batch_positions = kettle.lookup_poison_indices(ids)
            if len(batch_positions) > 0:
                inputs[batch_positions] += poison_delta[poison_slices].to(
                    **kettle.setup
                )

        if friendly_enabled:
            additive = torch.zeros_like(inputs)
            if "friendly" in noise_types and epoch >= kettle.args.friendly_begin_epoch:
                if friendly_state["bank"] is None:
                    raise RuntimeError(
                        "Friendly defense is enabled but no friendly noise is available."
                    )
                friendly_additive = get_friendly_noise_for_batch(
                    friendly_state["bank"], ids, kettle.setup, inputs.dtype
                )
                if friendly_additive is not None:
                    additive += friendly_additive

            random_types = tuple(t for t in noise_types if t != "friendly")
            if random_types:
                additive += sample_random_noise(
                    inputs,
                    random_types,
                    kettle.args.friendly_noise_eps,
                    kettle.ds,
                )
            inputs = clamp_to_normalized_bounds(
                inputs + additive, friendly_state["lower"], friendly_state["upper"]
            )

        # Add data augmentation
        if (
            defs.augmentations
        ):  # defs.augmentations is actually a string, but it is False if --noaugment
            inputs = kettle.augment(
                inputs, randgen=kettle.training_augmentation_randgen(inputs)
            )

        # #### Run defenses based on modifying input data #### #
        if activate_defenses:
            if defs.mixing_method["type"] != "":
                inputs, extra_labels, mixing_lmb = kettle.mixer(
                    inputs, labels, epoch=epoch
                )

            # Split Data
            if any(
                [s in defs.novel_defense["type"] for s in ["adversarial", "combine"]]
            ):
                [temp_targets, inputs, temp_true_labels, labels, temp_fake_label] = (
                    _split_data(
                        inputs,
                        labels,
                        target_selection=defs.novel_defense["target_selection"],
                    )
                )
            # Poison given data ('adversarial patch' for patch attacks lol)
            if "adversarial" in defs.novel_defense["type"]:
                model.eval()
                delta, additional_info = attacker.attack(
                    inputs,
                    labels,
                    temp_targets,
                    temp_true_labels,
                    temp_fake_label,
                    steps=defs.novel_defense["steps"],
                )

                # temp targets are modified for trigger attacks:
                # this already happens as a side effect for hidden-trigger, but not for patch
                if "patch" in defs.novel_defense["type"]:
                    temp_targets = temp_targets + additional_info

                inputs = inputs + delta  # Kind of a reparametrization trick

        # Switch into training mode
        list(model.children())[-1].train() if model.frozen else model.train()

        # Change loss function to include corrective terms if mixing with correction
        if (
            defs.mixing_method["type"] != "" and defs.mixing_method["correction"]
        ) and activate_defenses:

            def criterion(outputs, labels):
                return kettle.mixer.corrected_loss(
                    outputs, extra_labels, lmb=mixing_lmb, loss_fn=loss_fn
                )

        else:

            def criterion(outputs, labels):
                loss = loss_fn(outputs, labels)
                predictions = torch.argmax(outputs.data, dim=1)
                correct_preds = (predictions == labels).sum().item()
                return loss, correct_preds

        # #### Run defenses modifying the loss function #### #
        if activate_defenses:
            # Compute loss
            if "recombine" in defs.novel_defense["type"]:
                # Recombine poisoned inputs and targets into a single batch
                inputs = torch.cat((inputs, temp_targets))
                labels = torch.cat((labels, temp_true_labels))

        # Eval-mode L_adv of the search uses the BatchNorm statistics r_k from before this minibatch, so that
        # grad L_adv(theta_k, r_k) is determined by the history up to step k.
        adv_eval = bool(getattr(kettle.args, "wolfe_adv_eval", None)) and bool(kettle.args.wolfe)
        pre_buffers = [buffer.detach().clone() for buffer in model.buffers()] if adv_eval else None

        # Do normal model updates, possibly on modified inputs
        outputs = model(inputs)
        loss, preds = criterion(outputs, labels)
        correct_preds += preds

        total_preds += labels.shape[0]
        differentiable_params = [p for p in model.parameters() if p.requires_grad]

        loss.backward()
        epoch_loss += loss.item()
        scheduler_lrs = _optimizer_lrs(optimizer)
        scheduler_lr = scheduler_lrs[0]
        wolfe_active = (epoch > kettle.args.linesearch_epoch) and kettle.args.wolfe
        if not wolfe_active:
            current_lr = scheduler_lr
        skip_optimizer_step = False

        if kettle.args.track_alignment and not wolfe_active:
            step_metrics = check_cosine_similarity_from_train_grads(
                kettle, model, loss_fn, differentiable_params
            )
            record_step_metrics(step_metrics, batch)

        if wolfe_active:
            _device = kettle.setup["device"]
            _adv_x = torch.stack(
                [data[0] for data in kettle.targetset]
            ).to(**kettle.setup)
            _adv_y = torch.tensor(
                kettle.poison_setup["intended_class"],
                device=_device,
                dtype=torch.long,
            )
            _c2, _c1 = kettle.args.wolfe
            search_settings = _wolfe_search_settings(kettle.args)
            search_start = current_lr
            if fallback_mode:
                # Algorithm of the LNA draft: the accepted step as is when the search succeeds,
                # otherwise the predetermined fallback eta_j (j = k - k0 + 1 over all search steps).
                fallback_j = kettle._wolfe_fallback_j + 1
                kettle._wolfe_fallback_j = fallback_j
                if kettle._wolfe_fallback_beta is None:
                    beta = kettle.args.wolfe_fallback_beta
                    kettle._wolfe_fallback_beta = float(beta) if beta is not None else float(scheduler_lr)
                if kettle.args.wolfe_fallback_rule == "previous":
                    # (f) of the corollary: the learning rate applied at the previous step (beta at the first step).
                    previous = getattr(kettle, "_wolfe_previous_alpha", None)
                    fallback_eta = float(previous) if previous is not None else kettle._wolfe_fallback_beta
                else:
                    fallback_eta = _fallback_learning_rate(
                        kettle.args.wolfe_fallback_rule,
                        kettle._wolfe_fallback_beta,
                        kettle.args.wolfe_fallback_power,
                        fallback_j,
                        # n: all steps of the search period, from epoch linesearch_epoch + 1 to the last epoch.
                        horizon=(defs.epochs - (kettle.args.linesearch_epoch + 1)) * len(train_loader),
                    )
                band = getattr(kettle.args, "wolfe_band", None)
                if band is not None:
                    if "rule_settings" not in search_settings:
                        raise ValueError("--wolfe_band needs --wolfe_rule.")
                    # Band search: the step is searched in [eta_j / band, band * eta_j] around the reference
                    # eta_j, which is also the fallback, so every step stays within a factor band of eta_j.
                    low, high = fallback_eta / float(band), fallback_eta * float(band)
                    search_settings["rule_settings"]["bounds"] = (low, high)
                    search_start = min(max(search_start, low), high)
                elif getattr(kettle.args, "wolfe_fallback_clip", None) and kettle.args.wolfe_bounds is not None:
                    low, high = kettle.args.wolfe_bounds
                    fallback_eta = min(max(fallback_eta, float(low)), float(high))
            alpha = renewal_wolfecondition_stepsize(
                model=model,
                loss_fn=loss_fn,
                base_alpha=search_start,
                train_batch=(inputs, labels),
                adv_batch=(_adv_x, _adv_y),
                c1=_c1,
                c2=_c2,
                rho=kettle.args.wolfe_rho,
                max_iters=kettle.args.wolfe_max_iters,
                return_stats=True,
                use_mgda=kettle.args.wolfe_mgda,
                adv_temperature=kettle.args.wolfe_adv_temperature,
                max_alpha=(
                    scheduler_lr * 10
                    if getattr(kettle.args, "wolfe_scheduler_cap", True) and not fallback_mode
                    else None
                ),
                direction_fn=(
                    _sgd_update_direction_fn(optimizer, differentiable_params)
                    if fallback_mode
                    else None
                ),
                adv_eval=adv_eval,
                adv_buffers=pre_buffers,
                **search_settings,
            )
            raw_alpha, step_grads, alpha_stats = alpha
            if fallback_mode:
                wolfe_used = (
                    bool(alpha_stats.get("satisfied", False))
                    and float(raw_alpha) > 0
                    and not bool(alpha_stats.get("previous_lr_fallback", False))
                )
                if wolfe_used:
                    alpha = float(raw_alpha)
                    kettle._wolfe_success_alpha = alpha
                else:
                    alpha = fallback_eta
                kettle._wolfe_previous_alpha = float(alpha)
                alpha_stats.update(
                    raw_alpha=float(raw_alpha) if wolfe_used else None,
                    wolfe_used=wolfe_used,
                    fallback_eta=float(fallback_eta),
                    fallback_j=int(fallback_j),
                    step_skipped=alpha <= 0,
                )
            else:
                alpha = _bounded_wolfe_alpha(
                    raw_alpha,
                    reference_alpha=current_lr,
                    scheduler_alpha=scheduler_lr,
                    diagnostics=alpha_stats,
                    args=kettle.args,
                )
            alpha_stats["final_alpha"] = float(alpha)
            wolfe_batch_stats.append(alpha_stats)
            if step_grads is not None:
                _set_param_grads(differentiable_params, step_grads)
            if scheduler_lr > 0:
                alpha_scale = alpha / scheduler_lr
                _set_optimizer_lrs(
                    optimizer, [group_lr * alpha_scale for group_lr in scheduler_lrs]
                )
            else:
                optimizer.param_groups[0]["lr"] = alpha
            skip_optimizer_step = alpha <= 0
            if kettle.args.track_alignment:
                grad_cos_sim = alpha_stats.get("grad_cos_sim")
                if grad_cos_sim is not None:
                    record_step_metrics(
                        {
                            "cos_sim": grad_cos_sim,
                            "grad_norm_train": alpha_stats.get("grad_train_norm"),
                            "grad_norm_target": alpha_stats.get("grad_adv_norm"),
                            "dot_product": alpha_stats.get("grad_dot_product"),
                        },
                        batch,
                    )

        if activate_defenses:
            with torch.no_grad():
                # Enforce batch-wise privacy if necessary
                # This is a defense discussed in Hong et al., 2020
                # We enforce privacy on mini batches instead of instances to cope with effects on batch normalization
                # This is reasonble as Hong et al. discuss that defense against poisoning mostly arises from the addition
                # of noise to the gradient signal
                if defs.privacy["clip"] is not None:
                    torch.nn.utils.clip_grad_norm_(
                        differentiable_params, defs.privacy["clip"]
                    )
                if defs.privacy["noise"] is not None:
                    loc = torch.as_tensor(0.0, device=kettle.setup["device"])
                    clip_factor = (
                        defs.privacy["clip"]
                        if defs.privacy["clip"] is not None
                        else 1.0
                    )
                    scale = torch.as_tensor(
                        clip_factor * defs.privacy["noise"],
                        device=kettle.setup["device"],
                    )
                    if defs.privacy["distribution"] == "gaussian":
                        generator = torch.distributions.normal.Normal(
                            loc=loc, scale=scale
                        )
                    elif defs.privacy["distribution"] == "laplacian":
                        generator = torch.distributions.laplace.Laplace(
                            loc=loc, scale=scale
                        )
                    else:
                        raise ValueError(
                            f'Invalid distribution {defs.privacy["distribution"]} given.'
                        )
                    for param in differentiable_params:
                        param.grad += generator.sample(param.shape)

        if lr_replay is not None:
            _set_optimizer_lrs(
                optimizer, [lr_replay.next_lr(epoch, batch)] * len(scheduler_lrs)
            )

        step_lr = 0.0 if skip_optimizer_step else optimizer.param_groups[0]["lr"]
        record_step_learning_rate(
            batch, step_lr, scheduler_lr, wolfe_active, skip_optimizer_step
        )

        if diagnostics is not None:
            diagnostics.begin_step(
                model,
                epoch,
                batch,
                scheduler_lr,
                alpha_stats if wolfe_active else None,
            )
        if not skip_optimizer_step:
            optimizer.step()
        if diagnostics is not None and wolfe_active and pre_buffers is not None:
            # L_adv(theta_{k+1}, r_k): the step's own change, before the statistics move to r_{k+1}.
            current_buffers = [buffer.detach().clone() for buffer in model.buffers()]
            with torch.no_grad():
                for buffer, saved in zip(model.buffers(), pre_buffers):
                    buffer.copy_(saved)
                was_training = model.training
                model.eval()
                after_logits = model(_adv_x)
                model.train(was_training)
                for buffer, saved in zip(model.buffers(), current_buffers):
                    buffer.copy_(saved)
            diagnostics.current["search_adv_loss_after"] = float(loss_fn(after_logits, _adv_y).item())
        if diagnostics is not None:
            diagnostics.end_step(model, step_lr)
        if lr_replay is not None:
            _set_optimizer_lrs(optimizer, scheduler_lrs)
        if wolfe_active:
            _set_optimizer_lrs(optimizer, scheduler_lrs)
            if fallback_mode:
                # The next search starts from the last accepted Wolfe step, not from the fallback.
                current_lr = kettle._wolfe_success_alpha or scheduler_lr
            elif alpha > 0:
                current_lr = alpha
            elif not getattr(kettle.args, "wolfe_stabilize", True):
                current_lr = scheduler_lr
            kettle._wolfe_last_alpha = current_lr if current_lr > 0 else scheduler_lr
            kettle._wolfe_last_epoch = epoch

        is_final_training_step = (
            epoch == (defs.epochs - 1) and batch == (len(train_loader) - 1)
        )
        if (
            defs.scheduler in ("cyclic", "cosine", "cosine_warm", "linear")
            and not is_final_training_step
        ):
            scheduler.step()

        if kettle.args.dryrun:
            break
    if defs.scheduler == "step":
        scheduler.step()

    if epoch % defs.validate == 0 or epoch == (defs.epochs - 1):
        predictions, valid_loss = run_validation(
            model,
            loss_fn,
            valid_loader,
            kettle.poison_setup["intended_class"],
            kettle.poison_setup["target_class"],
            kettle.setup,
            kettle.args.dryrun,
        )
        target_acc, target_loss, target_clean_acc, target_clean_loss, ranks = check_targets(
            model,
            loss_fn,
            kettle.targetset,
            kettle.poison_setup["intended_class"],
            kettle.poison_setup["target_class"],
            kettle.setup,
        )
        stats["target_margins"].append(target_margin(model, kettle))
    else:
        predictions, valid_loss = None, None
        target_acc, target_loss, target_clean_acc, target_clean_loss = [None] * 4
        ranks = None

    if defs.scheduler == "reduce_on_plateau":
        # ReduceLROnPlateau counts patience in step() calls, so it must be fed a
        # metric every epoch. On non-logging epochs valid_loss is None above, so
        # run a lightweight validation pass purely to drive the scheduler.
        if valid_loss is not None:
            plateau_metric = valid_loss
        else:
            _, plateau_metric = run_validation(
                model,
                loss_fn,
                valid_loader,
                kettle.poison_setup["intended_class"],
                kettle.poison_setup["target_class"],
                kettle.setup,
                kettle.args.dryrun,
            )
        scheduler.step(plateau_metric)

    if diagnostics is not None:
        diagnostics.end_epoch(model, epoch, defs.epochs, poison_delta)

    wolfe_condition_rates = _append_wolfe_epoch_stats(stats, wolfe_batch_stats)
    current_lr = optimizer.param_groups[0]["lr"]
    cos_sim = ave_cos / cosine_batches if cosine_batches > 0 else None
    alignment_positive_batch_ratio = (
        positive_cosine_batches / cosine_batches if cosine_batches > 0 else None
    )
    print_and_save_stats(
        kettle,
        epoch,
        stats,
        current_lr,
        epoch_loss / (batch + 1),
        correct_preds / total_preds,
        predictions,
        valid_loss,
        target_acc,
        target_loss,
        target_clean_acc,
        target_clean_loss,
        cos_sim,
        ranks,
        alignment_positive_batch_ratio=alignment_positive_batch_ratio,
        alignment_positive_batches=positive_cosine_batches if cosine_batches > 0 else None,
        alignment_tracked_batches=cosine_batches if cosine_batches > 0 else None,
    )
    _log_wolfe_epoch_condition_rates(epoch, wolfe_condition_rates)


def run_validation(
    model, criterion, dataloader, intended_class, original_class, setup, dryrun=False
):
    """Get accuracy of model relative to dataloader.

    Hint: The validation numbers in "base" and "target" explicitely reference the first label in intended_class and
    the first label in original_class.
    """
    model.eval()
    intended_class = torch.tensor(intended_class).to(
        device=setup["device"], dtype=torch.long
    )
    original_class = torch.tensor(original_class).to(
        device=setup["device"], dtype=torch.long
    )
    predictions = defaultdict(lambda: dict(correct=0, total=0))

    loss = 0

    with torch.no_grad():
        for i, (inputs, targets, _) in enumerate(dataloader):
            inputs = inputs.to(**setup)
            targets = targets.to(
                device=setup["device"], dtype=torch.long, non_blocking=NON_BLOCKING
            )
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            loss += criterion(outputs, targets).item()
            predictions["all"]["total"] += targets.shape[0]
            predictions["all"]["correct"] += (predicted == targets).sum().item()

            predictions["base"]["total"] += (targets == intended_class[0]).sum().item()
            predictions["base"]["correct"] += (
                (predicted == targets)[targets == intended_class[0]].sum().item()
            )

            predictions["target"]["total"] += (targets == original_class).sum().item()
            predictions["target"]["correct"] += (
                (predicted == targets)[targets == original_class].sum().item()
            )

            if dryrun:
                break

    for key in predictions.keys():
        if predictions[key]["total"] > 0:
            predictions[key]["avg"] = (
                predictions[key]["correct"] / predictions[key]["total"]
            )
        else:
            predictions[key]["avg"] = float("nan")

    loss_avg = loss / (i + 1)
    return predictions, loss_avg


def check_targets(model, criterion, targetset, intended_class, original_class, setup):
    """Get accuracy and loss for all targets on their intended class."""
    model.eval()
    if len(targetset) > 0:

        target_images = torch.stack([data[0] for data in targetset]).to(**setup)
        intended_labels = torch.tensor(intended_class).to(
            device=setup["device"], dtype=torch.long
        )
        original_labels = torch.stack(
            [
                torch.as_tensor(data[1], device=setup["device"], dtype=torch.long)
                for data in targetset
            ]
        )
        with torch.no_grad():
            outputs = model(target_images)
            predictions = torch.argmax(outputs, dim=1)

            loss_intended = criterion(outputs, intended_labels)
            accuracy_intended = (
                predictions == intended_labels
            ).sum().float() / predictions.size(0)
            loss_clean = criterion(outputs, original_labels)
            accuracy_clean = (
                predictions == original_labels
            ).sum().float() / predictions.size(0)

            # Compute softmax along the class dimension (dim=1).
            softmax_outputs = torch.softmax(outputs, dim=1)
            ranks = []
            for i in range(softmax_outputs.shape[0]):
                sorted_probs, sorted_indices = torch.sort(softmax_outputs[i], descending=True)
                # Compute the one-based rank.
                rank = (sorted_indices == intended_labels[i]).nonzero(as_tuple=True)[0].item() + 1
                ranks.append(rank)

        return (
            accuracy_intended.item(),
            loss_intended.item(),
            accuracy_clean.item(),
            loss_clean.item(),
            ranks
        )
    else:
        return 0, 0, 0, 0


def _split_data(inputs, labels, target_selection="sep-half"):
    """Split data for meta update steps and other defenses."""
    batch_size = inputs.shape[0]
    #  shuffle/sep-half/sep-1/sep-10
    if target_selection == "shuffle":
        shuffle = torch.randperm(batch_size, device=inputs.device)
        temp_targets = inputs[shuffle].detach().clone()
        temp_true_labels = labels[shuffle].clone()
        temp_fake_label = labels
    elif target_selection == "michael":  # experimental option
        temp_targets = inputs
        temp_true_labels = labels
        bins = torch.bincount(labels, minlength=10)  # this is only valid for CIFAR-10
        least_appearing_label = bins.argmin()
        temp_fake_label = least_appearing_label.repeat(batch_size)
    elif target_selection == "sep-half":
        temp_targets, inputs = inputs[: batch_size // 2], inputs[batch_size // 2 :]
        temp_true_labels, labels = labels[: batch_size // 2], labels[batch_size // 2 :]
        temp_fake_label = labels.mode(keepdim=True)[0].repeat(batch_size // 2)
    elif target_selection == "sep-1":
        temp_targets, inputs = inputs[0:1], inputs[1:]
        temp_true_labels, labels = labels[0:1], labels[1:]
        temp_fake_label = labels.mode(keepdim=True)[0]
    elif target_selection == "sep-10":
        temp_targets, inputs = inputs[0:10], inputs[10:]
        temp_true_labels, labels = labels[0:10], labels[10:]
        temp_fake_label = labels.mode(keepdim=True)[0].repeat(10)
    elif "sep-p" in target_selection:
        p = int(target_selection.split("sep-p")[1])
        p_actual = int(p * batch_size / 128)
        if p_actual > batch_size or p_actual < 1:
            raise ValueError(
                f"Invalid sep-p option given with p={p}. Should be p in [1, 128], "
                f"which will be scaled to the current batch size."
            )
        (
            inputs,
            temp_targets,
        ) = (
            inputs[0:p_actual],
            inputs[p_actual:],
        )
        labels, temp_true_labels = labels[0:p_actual], labels[p_actual:]
        temp_fake_label = labels.mode(keepdim=True)[0].repeat(batch_size - p_actual)

    else:
        raise ValueError(f"Invalid selection strategy {target_selection}.")
    return temp_targets, inputs, temp_true_labels, labels, temp_fake_label


def get_optimizers(model, args, defs):
    """Construct optimizer as given in defs."""
    # For transfer learning, we restrict the parameters to be optimized.
    # This filter should only trigger if self.args.scenario == 'transfer'
    optimized_parameters = filter(lambda p: p.requires_grad, model.parameters())

    if defs.optimizer == "SGD":
        optimizer = torch.optim.SGD(
            optimized_parameters,
            lr=defs.lr,
            momentum=0.9,
            weight_decay=defs.weight_decay,
            nesterov=True,
        )
    elif defs.optimizer == "SGD-basic":
        optimizer = torch.optim.SGD(
            optimized_parameters,
            lr=defs.lr,
            momentum=0.0,
            weight_decay=defs.weight_decay,
            nesterov=False,
        )
    elif defs.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(
            optimized_parameters, lr=defs.lr, weight_decay=defs.weight_decay
        )
    elif defs.optimizer == "Adam":
        optimizer = torch.optim.Adam(
            optimized_parameters, lr=defs.lr, weight_decay=defs.weight_decay
        )
    # Set the total image count for each dataset.
    if args.dataset == "CIFAR100":
        total_images = 50_000
    elif args.dataset == "CIFAR10":
        total_images = 50_000
    elif args.dataset == "MNIST":
        total_images = 60_000
    elif args.dataset in ["ImageNet", "ImageNet1k"]:
        total_images = 1_281_167  # ImageNet-1k image count
    elif args.dataset == "TinyImageNet":
        total_images = 100_000  # TinyImageNet training image count
    else:
        total_images = 50_000  # Default image count
    batches_per_epoch = max(total_images // defs.batch_size, 1)
    effective_batches = max(batches_per_epoch * defs.epochs, 1)
    if getattr(args, "step_milestones", None):
        step_milestones = sorted(set(args.step_milestones))
    else:
        step_milestones = sorted(
            {
                int(defs.epochs // 2.667),
                int(defs.epochs // 1.6),
                int(defs.epochs // 1.142),
            }
        )
    step_milestones = [milestone for milestone in step_milestones if 0 < milestone < defs.epochs]
    # Final learning rate of cosine and linear; 0 unless --lr_min is given.
    lr_min = getattr(args, "lr_min", None) or 0.0
    if defs.scheduler == "cyclic":
        # todo: unmake this magic number that only works on cifar.
        # but when are we going to use this scheduler anyway?
        print(
            f"Optimization will run over {effective_batches} effective batches in a 1-cycle policy."
        )
        scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=defs.lr / 100,
            max_lr=defs.lr,
            step_size_up=max(effective_batches // 2, 1),
            cycle_momentum=True if defs.optimizer in ["SGD"] else False,
        )
    elif defs.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=step_milestones or [10_000],
            gamma=0.1,
        )
    elif defs.scheduler == "linear":
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=lr_min / defs.lr,
            total_iters=effective_batches,
        )
    elif defs.scheduler == "none":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[10_000, 15_000, 25_000], gamma=1
        )
    elif defs.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=effective_batches,
            eta_min=lr_min,
        )
    elif defs.scheduler == "cosine_warm":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=max(batches_per_epoch * max(defs.epochs // 4, 1), 1),
        )
    elif defs.scheduler == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.1,
            patience=5,
        )
    else:
        raise ValueError(f"Unknown scheduler {defs.scheduler}.")
    return optimizer, scheduler
