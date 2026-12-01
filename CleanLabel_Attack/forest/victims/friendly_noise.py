"""Utilities for friendly-noise style input defenses."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class FriendlyNoiseBank:
    """Per-sample friendly perturbations indexed by dataset id."""

    ids: torch.Tensor
    noise: torch.Tensor
    lookup: torch.Tensor


def friendly_defense_active(args, defs, poison_delta, pretraining_phase):
    return (
        defs.novel_defense.get("type", "") == "friendly"
        and poison_delta is not None
        and not pretraining_phase
    )


def normalized_input_bounds(dm, ds):
    lower = -dm / ds
    upper = (1.0 - dm) / ds
    return lower, upper


def clamp_to_normalized_bounds(inputs, lower, upper):
    return torch.max(torch.min(inputs, upper), lower)


def _friendly_criterion(loss_name):
    if loss_name == "MSE":
        return torch.nn.MSELoss()
    if loss_name == "KL":
        return torch.nn.KLDivLoss(reduction="batchmean", log_target=True)
    raise ValueError(f"Unsupported friendly loss: {loss_name}")


def _friendly_objective(output_noisy, output_clean, eps_clamped, criterion, mu):
    emp_risk = criterion(output_noisy, output_clean)
    constraint = torch.mean(torch.square(eps_clamped))
    return emp_risk - mu * constraint


def build_friendly_loader(dataset, batch_size):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=False,
    )


def generate_friendly_noise(
    model,
    dataloader,
    setup,
    *,
    friendly_epochs,
    friendly_lr,
    friendly_mu,
    friendly_clamp,
    friendly_noise_eps,
    friendly_loss,
    dm,
    ds,
    dryrun=False,
):
    """Generate one perturbation per sample, following the friendly-noise objective."""
    if friendly_epochs <= 0:
        raise ValueError("friendly_epochs must be positive.")

    device = setup["device"]
    dtype = setup["dtype"]
    criterion = _friendly_criterion(friendly_loss)
    lower, upper = normalized_input_bounds(dm, ds)

    clamp_bound = (friendly_clamp / 255.0) / ds
    init_bound = (min(friendly_clamp, friendly_noise_eps) / 255.0) / ds
    if friendly_epochs >= 4:
        milestones = sorted(
            set(
                m
                for m in [friendly_epochs // 2, (friendly_epochs * 3) // 4]
                if 0 < m < friendly_epochs
            )
        )
    else:
        milestones = []

    model.eval()
    id_chunks = []
    noise_chunks = []

    for inputs, _, ids in dataloader:
        inputs = inputs.to(device=device, dtype=dtype, non_blocking=True)
        batch_ids = torch.as_tensor(ids, dtype=torch.long).view(-1).cpu()

        eps = ((torch.rand_like(inputs) * 2.0) - 1.0) * init_bound
        eps = torch.nn.Parameter(eps)
        optimizer = torch.optim.SGD([eps], lr=friendly_lr, momentum=0.9, nesterov=True)
        scheduler = (
            torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones)
            if milestones
            else None
        )

        with torch.no_grad():
            output_clean = model(inputs)
            if friendly_loss == "KL":
                output_clean = F.log_softmax(output_clean, dim=1)

        for _ in range(friendly_epochs):
            eps_clamped = torch.max(torch.min(eps, clamp_bound), -clamp_bound)
            perturbed = clamp_to_normalized_bounds(inputs + eps_clamped, lower, upper)
            output_noisy = model(perturbed)
            if friendly_loss == "KL":
                output_noisy = F.log_softmax(output_noisy, dim=1)

            loss = _friendly_objective(
                output_noisy, output_clean, eps_clamped, criterion, friendly_mu
            )
            optimizer.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        final_eps = torch.max(torch.min(eps.detach(), clamp_bound), -clamp_bound)
        id_chunks.append(batch_ids)
        noise_chunks.append(final_eps.to(device="cpu", dtype=torch.float16))
        if dryrun:
            break

    if not id_chunks:
        empty = torch.empty(0, dtype=torch.long)
        return FriendlyNoiseBank(ids=empty, noise=torch.empty(0), lookup=torch.empty(0))

    bank_ids = torch.cat(id_chunks, dim=0)
    bank_noise = torch.cat(noise_chunks, dim=0)
    lookup = torch.full((int(bank_ids.max().item()) + 1,), -1, dtype=torch.long)
    lookup[bank_ids] = torch.arange(bank_ids.shape[0], dtype=torch.long)
    return FriendlyNoiseBank(ids=bank_ids, noise=bank_noise, lookup=lookup)


def get_friendly_noise_for_batch(bank, ids, setup, dtype):
    if bank is None or bank.ids.numel() == 0:
        return None
    batch_ids = torch.as_tensor(ids, dtype=torch.long).view(-1).cpu()
    output = torch.zeros(
        (batch_ids.shape[0], *bank.noise.shape[1:]), dtype=bank.noise.dtype
    )
    valid_id_mask = batch_ids < bank.lookup.shape[0]
    if torch.any(valid_id_mask):
        valid_ids = batch_ids[valid_id_mask]
        valid_positions = bank.lookup[valid_ids]
        found_mask = valid_positions >= 0
        if torch.any(found_mask):
            output_indices = torch.nonzero(valid_id_mask, as_tuple=True)[0][found_mask]
            output[output_indices] = bank.noise[valid_positions[found_mask]]
    return output.to(device=setup["device"], dtype=dtype, non_blocking=True)


def sample_random_noise(inputs, noise_types, noise_eps, ds):
    if not noise_types:
        return torch.zeros_like(inputs)

    scale = (noise_eps / 255.0) / ds
    additive = torch.zeros_like(inputs)
    if "uniform" in noise_types:
        additive += ((torch.rand_like(inputs) * 2.0) - 1.0) * scale
    if "gaussian" in noise_types:
        additive += torch.randn_like(inputs) * scale
    if "bernoulli" in noise_types:
        bernoulli = (torch.rand_like(inputs) > 0.5).to(inputs.dtype) * 2.0 - 1.0
        additive += bernoulli * scale
    return additive
