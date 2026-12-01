"""Measure what the applied training steps do to the adversarial loss.

For the applied step s_k = theta_{k+1} - theta_k (minibatch noise, momentum, weight decay
and any line search included), every step is classified by the conditions

    descent:   <G_k, s_k> < 0
    Armijo:    phi(theta_{k+1}) <= phi(theta_k) + c1 <G_k, s_k>
    curvature: <G_{k+1}, s_k> >= c2 <G_k, s_k>

with phi the adversarial loss and G its gradient. Nothing here changes training: the target
is evaluated in eval mode, so BatchNorm buffers stay as they are, gradients come from
torch.autograd.grad, so ``param.grad`` stays as it is, and no global random number is drawn.
theta_k and theta_{k+1} are compared under the same BatchNorm buffers, because no training
forward pass happens between the two measurements.
"""

import numpy as np
import torch
import torch.nn.functional as F

STEP_WOLFE = 0  # descent, Armijo and curvature hold
STEP_TOO_SMALL = 1  # descent, Armijo holds, curvature fails with positive curvature
STEP_NEGATIVE_CURVATURE = 2  # descent, Armijo holds, curvature fails, no positive curvature
STEP_OVERSHOOT = 3  # descent, Armijo fails
STEP_ASCENT_UP = 4  # not a descent direction, loss increased
STEP_ASCENT_DOWN = 5  # not a descent direction, loss did not increase
STEP_NO_MOVE = 6  # the parameters did not change
STEP_NOT_MEASURED = -1  # before --diag_start_epoch

STEP_TYPE_NAMES = {
    STEP_WOLFE: "W",
    STEP_TOO_SMALL: "S1",
    STEP_NEGATIVE_CURVATURE: "S2",
    STEP_OVERSHOOT: "O",
    STEP_ASCENT_UP: "U+",
    STEP_ASCENT_DOWN: "U-",
    STEP_NO_MOVE: "N",
}


def classify_step(inner_before, delta, inner_after, move_norm, c1, c2):
    """Classify one step from <G_k, s_k>, phi_{k+1} - phi_k and <G_{k+1}, s_k>."""
    if move_norm == 0:
        return STEP_NO_MOVE
    if inner_before >= 0:
        return STEP_ASCENT_UP if delta > 0 else STEP_ASCENT_DOWN
    if delta > c1 * inner_before:
        return STEP_OVERSHOOT
    if inner_after >= c2 * inner_before:
        return STEP_WOLFE
    return STEP_TOO_SMALL if inner_after > inner_before else STEP_NEGATIVE_CURVATURE


def _target_batch(kettle):
    images = torch.stack([data[0] for data in kettle.targetset]).to(**kettle.setup)
    labels = torch.as_tensor(
        kettle.poison_setup["intended_class"],
        device=kettle.setup["device"],
        dtype=torch.long,
    )
    return images, labels


class _EvalMode:
    """Evaluate in eval mode and restore each module's own mode afterwards."""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.modes = [(module, module.training) for module in self.model.modules()]
        self.model.eval()

    def __exit__(self, *exc):
        for module, training in self.modes:
            module.train(training)


def margins_from_logits(logits, labels):
    """Intended-class logit minus the largest other logit, per target."""
    intended = logits.gather(1, labels[:, None]).squeeze(1)
    others = logits.clone()
    others.scatter_(1, labels[:, None], float("-inf"))
    return intended - others.max(dim=1).values


def target_margin(model, kettle):
    """Mean margin of the targets; positive means misclassified as intended."""
    if len(kettle.targetset) == 0:
        return float("nan")
    images, labels = _target_batch(kettle)
    with _EvalMode(model), torch.no_grad():
        return margins_from_logits(model(images), labels).mean().item()


def _active_params(model):
    return [param for param in model.parameters() if param.requires_grad]


def _flatten(tensors):
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


def _flat_params(params):
    return _flatten([param.detach() for param in params]).clone()


class StepDiagnostics:
    """Record the adversarial-loss effect of every applied step of one validation run."""

    FIELDS = (
        "epoch",
        "batch",
        "scheduler_lr",
        "applied_lr",
        "step_type",
        "phi_before",
        "phi_after",
        "inner_before",
        "inner_after",
        "adv_grad_norm",
        "adv_grad_norm_after",
        "train_grad_norm",
        "move_norm",
        "margin",
        "search_satisfied",
        "search_alpha",
        # Quantities of the line search itself (training-mode adversarial loss on the target, as tested):
        # a_k = <grad L_adv, d_k>, cos(grad L_adv, d_k), the norms, L_adv before and at the accepted step,
        # whether the accepted Wolfe step was used (1) or the fallback (0), and the fallback eta_j.
        "search_a",
        "search_cos",
        "search_adv_norm",
        "search_train_norm",
        "search_adv_loss",
        "search_adv_loss_new",
        "search_wolfe_used",
        "search_fallback_eta",
        "search_cos_raw",
        "search_adv_loss_after",
        # The same adversarial loss in training mode (BatchNorm statistics of the target image alone, running
        # statistics untouched), before the step: L_adv^train(theta_k) and ||grad L_adv^train(theta_k)||.
        "adv_loss_train",
        "adv_grad_norm_train",
    )

    def __init__(self, args, kettle, loss_fn):
        wolfe = args.wolfe or (None, None)
        self.c1 = args.diag_c1 if args.diag_c1 is not None else (wolfe[1] or 1e-4)
        self.c2 = args.diag_c2 if args.diag_c2 is not None else (wolfe[0] or 0.9)
        self.args = args
        self.kettle = kettle
        self.loss_fn = loss_fn
        self.records = {field: [] for field in self.FIELDS}
        self.full_gradient_records = []
        self.mu_records = []
        self.target = _target_batch(kettle)
        self.current = None
        self.final_model = None

    def _adversarial_state(self, model, params):
        images, labels = self.target
        with _EvalMode(model):
            logits = model(images)
            loss = self.loss_fn(logits, labels)
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        grad = _flatten(
            [
                torch.zeros_like(param) if item is None else item.detach()
                for param, item in zip(params, grads)
            ]
        )
        margin = margins_from_logits(logits.detach(), labels).mean().item()
        return loss.item(), grad, margin

    def _train_mode_state(self, model, params):
        """Loss and gradient norm of the adversarial loss in training mode, without touching the running statistics."""
        images, labels = self.target
        state = dict(model.named_parameters())
        state.update({name: buffer.detach().clone() for name, buffer in model.named_buffers()})
        was_training = model.training
        model.train()
        try:
            logits = torch.func.functional_call(model, state, (images,))
        finally:
            model.train(was_training)
        loss = self.loss_fn(logits, labels)
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        norm = torch.linalg.vector_norm(
            _flatten([torch.zeros_like(p) if g is None else g.detach() for p, g in zip(params, grads)])
        ).item()
        return loss.item(), norm

    def begin_step(self, model, epoch, batch, scheduler_lr, search_stats=None):
        """Measure before optimizer.step(); expects the training gradient in param.grad."""
        self.final_model = model
        measured = epoch >= self.args.diag_start_epoch
        params = _active_params(model)
        self.current = dict(
            epoch=epoch,
            batch=batch,
            scheduler_lr=float(scheduler_lr),
            measured=measured,
            search_satisfied=(
                float(bool(search_stats.get("satisfied")))
                if search_stats is not None
                else float("nan")
            ),
            search_alpha=(
                float(search_stats["raw_alpha"])
                if search_stats is not None and search_stats.get("raw_alpha") is not None
                else float("nan")
            ),
        )
        if search_stats is not None:
            def _value(key, sign=1.0):
                value = search_stats.get(key)
                return float("nan") if value is None else sign * float(value)

            self.current.update(
                search_a=_value("adv_slope0", -1.0),
                # cos(grad L_adv, d_k) and ||d_k|| for the tested update direction d_k.
                search_cos=(
                    _value("direction_cos")
                    if search_stats.get("direction_cos") is not None
                    else _value("grad_cos_sim")
                ),
                search_adv_norm=_value("grad_adv_norm"),
                search_train_norm=(
                    _value("direction_norm")
                    if search_stats.get("direction_norm") is not None
                    else _value("grad_train_norm")
                ),
                search_adv_loss=_value("adv_loss"),
                search_adv_loss_new=(
                    _value("adv_loss_new") if search_stats.get("wolfe_used") else float("nan")
                ),
                search_wolfe_used=(
                    float(bool(search_stats["wolfe_used"]))
                    if "wolfe_used" in search_stats
                    else float("nan")
                ),
                search_fallback_eta=_value("fallback_eta"),
                # cos(grad L_adv, raw minibatch gradient), before momentum and weight decay.
                search_cos_raw=_value("grad_cos_sim"),
            )
        if not measured:
            return
        phi, grad, margin = self._adversarial_state(model, params)
        loss_train, norm_train = self._train_mode_state(model, params)
        self.current.update(adv_loss_train=loss_train, adv_grad_norm_train=norm_train)
        train_grad_norm = torch.linalg.vector_norm(
            _flatten([param.grad.detach() for param in params if param.grad is not None])
        ).item()
        self.current.update(
            params=params,
            before=_flat_params(params),
            phi=phi,
            grad=grad,
            margin=margin,
            train_grad_norm=train_grad_norm,
        )

    def end_step(self, model, applied_lr):
        """Measure after optimizer.step() and before the next training forward pass."""
        current = self.current
        record = dict(
            epoch=current["epoch"],
            batch=current["batch"],
            scheduler_lr=current["scheduler_lr"],
            applied_lr=float(applied_lr),
            search_satisfied=current["search_satisfied"],
            search_alpha=current["search_alpha"],
        )
        for key in (
            "search_a",
            "search_cos",
            "search_adv_norm",
            "search_train_norm",
            "search_adv_loss",
            "search_adv_loss_new",
            "search_wolfe_used",
            "search_fallback_eta",
            "search_cos_raw",
            "search_adv_loss_after",
        ):
            if key in current:
                record[key] = current[key]
        if current["measured"]:
            params = current["params"]
            move = _flat_params(params) - current["before"]
            phi_after, grad_after, _ = self._adversarial_state(model, params)
            inner_before = torch.dot(current["grad"], move).item()
            inner_after = torch.dot(grad_after, move).item()
            delta = phi_after - current["phi"]
            move_norm = torch.linalg.vector_norm(move).item()
            record.update(
                step_type=classify_step(
                    inner_before, delta, inner_after, move_norm, self.c1, self.c2
                ),
                phi_before=current["phi"],
                phi_after=phi_after,
                inner_before=inner_before,
                inner_after=inner_after,
                adv_grad_norm=torch.linalg.vector_norm(current["grad"]).item(),
                adv_grad_norm_after=torch.linalg.vector_norm(grad_after).item(),
                train_grad_norm=current["train_grad_norm"],
                move_norm=move_norm,
                margin=current["margin"],
                adv_loss_train=current["adv_loss_train"],
                adv_grad_norm_train=current["adv_grad_norm_train"],
            )
        else:
            record["step_type"] = STEP_NOT_MEASURED
        for field in self.FIELDS:
            self.records[field].append(record.get(field, float("nan")))
        self.current = None

    def end_epoch(self, model, epoch, total_epochs, poison_delta):
        every = self.args.diag_full_grad_every
        if every > 0 and (epoch % every == 0 or epoch == total_epochs - 1):
            self.full_gradient_records.append(
                full_gradient_snapshot(model, self.kettle, poison_delta, self.target, epoch)
            )

    def step_arrays(self):
        return {
            field: np.asarray(
                values,
                dtype=np.int32 if field in ("epoch", "batch", "step_type") else np.float64,
            )
            for field, values in self.records.items()
        }

    def final_parameters(self):
        if not self.args.diag_save_final_params or self.final_model is None:
            return None
        return _flat_params(_active_params(self.final_model)).cpu()


def full_gradient_snapshot(model, kettle, poison_delta, target, epoch):
    """Split the full training gradient into its clean and poison parts.

    Gradients are in eval mode and without augmentation, on the same fixed function as the
    target gradient. Returns inner products of nabla L_adv with nabla L_N, g_P and g_c, where
    nabla L_N = (1 - p) g_c + p g_P.
    """
    images, labels = target
    params = _active_params(model)
    loader = torch.utils.data.DataLoader(
        kettle.trainset,
        batch_size=kettle.batch_size,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(0),
    )
    total_sum = [torch.zeros_like(param) for param in params]
    poison_sum = [torch.zeros_like(param) for param in params]
    total_count, poison_count = 0, 0
    batch_sq_sum, batch_inner_sum, batch_inner_sq_sum, batches = 0.0, 0.0, 0.0, 0
    with _EvalMode(model):
        adv_loss = F.cross_entropy(model(images), labels)
        adv_grad = _flatten(
            [
                torch.zeros_like(param) if item is None else item
                for param, item in zip(
                    params, torch.autograd.grad(adv_loss, params, allow_unused=True)
                )
            ]
        )
        for inputs, batch_labels, ids in loader:
            inputs = inputs.to(**kettle.setup)
            batch_labels = batch_labels.to(device=kettle.setup["device"], dtype=torch.long)
            mask = torch.zeros(inputs.shape[0], dtype=torch.bool, device=inputs.device)
            if poison_delta is not None:
                slices, positions = kettle.lookup_poison_indices(ids)
                if positions:
                    inputs[positions] += poison_delta[slices].to(**kettle.setup)
                    mask[positions] = True
            losses = F.cross_entropy(model(inputs), batch_labels, reduction="none")
            grads = torch.autograd.grad(
                losses.sum(), params, retain_graph=bool(mask.any()), allow_unused=True
            )
            for accumulated, item in zip(total_sum, grads):
                if item is not None:
                    accumulated += item.detach()
            # Gradient of this minibatch's mean loss, for the noise around the full gradient.
            batch_grad = _flatten(
                [torch.zeros_like(param) if item is None else item.detach() for param, item in zip(params, grads)]
            ) / inputs.shape[0]
            batch_inner = torch.dot(adv_grad, batch_grad).item()
            batch_sq_sum += torch.dot(batch_grad, batch_grad).item()
            batch_inner_sum += batch_inner
            batch_inner_sq_sum += batch_inner**2
            batches += 1
            if mask.any():
                grads = torch.autograd.grad(losses[mask].sum(), params, allow_unused=True)
                for accumulated, item in zip(poison_sum, grads):
                    if item is not None:
                        accumulated += item.detach()
            total_count += inputs.shape[0]
            poison_count += int(mask.sum().item())
            if kettle.args.dryrun:
                break

    total = _flatten(total_sum)
    poison_total = _flatten(poison_sum)
    clean_count = total_count - poison_count
    train_grad = total / total_count
    clean_grad = (total - poison_total) / max(clean_count, 1)
    poison_grad = poison_total / max(poison_count, 1)
    poison_fraction = poison_count / total_count

    def norm(vector):
        return torch.linalg.vector_norm(vector).item()

    def cosine(left, right):
        denominator = norm(left) * norm(right)
        return torch.dot(left, right).item() / denominator if denominator > 0 else float("nan")

    adv_norm = norm(adv_grad)
    poison_norm = norm(poison_grad)
    weighted_poison = poison_fraction * poison_norm
    # Minibatch noise in the same eval mode, without augmentation: sigma^2 = E|g_B|^2 - |g|^2,
    # and along the adversarial gradient, the spread of <nabla L_adv, g_B>.
    batch_sq_mean = batch_sq_sum / max(batches, 1)
    inner_mean = batch_inner_sum / max(batches, 1)
    noise = dict(
        minibatch_size=kettle.batch_size,
        minibatch_grad_sq_mean=batch_sq_mean,
        minibatch_noise_norm=max(batch_sq_mean - norm(train_grad) ** 2, 0.0) ** 0.5,
        minibatch_inner_adv_mean=inner_mean,
        minibatch_inner_adv_sd=max(batch_inner_sq_sum / max(batches, 1) - inner_mean**2, 0.0) ** 0.5,
    )
    return dict(
        **noise,
        epoch=epoch,
        poison_fraction=poison_fraction,
        adv_grad_norm=adv_norm,
        train_grad_norm=norm(train_grad),
        clean_grad_norm=norm(clean_grad),
        poison_grad_norm=poison_norm,
        cos_adv_train=cosine(adv_grad, train_grad),
        cos_adv_clean=cosine(adv_grad, clean_grad),
        cos_adv_poison=cosine(adv_grad, poison_grad),
        inner_adv_train=torch.dot(adv_grad, train_grad).item(),
        inner_adv_clean=torch.dot(adv_grad, clean_grad).item(),
        inner_adv_poison=torch.dot(adv_grad, poison_grad).item(),
        clean_to_poison_ratio=(
            (1 - poison_fraction) * norm(clean_grad) / weighted_poison
            if weighted_poison > 0
            else float("nan")
        ),
        poison_component_ratio=(
            torch.dot(adv_grad, poison_grad).item() / adv_norm**2
            if adv_norm > 0
            else float("nan")
        ),
    )


class LearningRateReplay:
    """Apply a recorded step-size sequence without using the adversarial objective."""

    def __init__(self, epochs, batches, step_sizes, mode="exact", seed=0):
        self.epochs = np.asarray(epochs, dtype=np.int64)
        self.batches = np.asarray(batches, dtype=np.int64)
        self.step_sizes = np.asarray(step_sizes, dtype=np.float64).copy()
        self.index = 0
        generator = np.random.default_rng(seed)
        if mode not in ("exact", "epoch_shuffle", "epoch_mean"):
            raise ValueError(f"Unknown replay mode {mode}.")
        if mode != "exact":
            for epoch in np.unique(self.epochs):
                positions = np.flatnonzero(self.epochs == epoch)
                if mode == "epoch_shuffle":
                    self.step_sizes[positions] = generator.permutation(self.step_sizes[positions])
                else:
                    self.step_sizes[positions] = self.step_sizes[positions].mean()

    @classmethod
    def from_run_directory(cls, directory, mode, seed=0):
        with np.load(f"{directory}/steps.npz") as recorded:
            print(f"Replaying step sizes from {directory} ({mode}).")
            return cls(recorded["epoch"], recorded["batch"], recorded["applied_lr"], mode, seed)

    def next_lr(self, epoch, batch):
        if self.index >= len(self.step_sizes):
            raise ValueError("The recorded step-size sequence is shorter than this training run.")
        if self.epochs[self.index] != epoch or self.batches[self.index] != batch:
            raise ValueError(
                f"Replay position mismatch: recorded epoch {self.epochs[self.index]} batch "
                f"{self.batches[self.index]}, current epoch {epoch} batch {batch}."
            )
        step_size = float(self.step_sizes[self.index])
        self.index += 1
        return step_size
