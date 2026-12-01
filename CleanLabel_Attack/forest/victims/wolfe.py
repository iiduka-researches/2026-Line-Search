"""Weak-Wolfe line search on the adversarial loss and its per-epoch statistics.

The search direction is the (minibatch) training gradient; the step size is chosen
from the adversarial objective. See ``run_step`` in ``training.py`` for how the result
is bounded and applied to the optimizer.
"""

import copy
import math

import torch
import torch.nn.functional as F


def flatten_params(xs):
    return torch.cat([x.detach().flatten() for x in xs])


def dot_params(xs, ys):
    return sum(torch.dot(x.flatten(), y.flatten()) for x, y in zip(xs, ys))


def _optimizer_lrs(optimizer):
    return [group["lr"] for group in optimizer.param_groups]


def _set_optimizer_lrs(optimizer, lrs):
    for group, lr in zip(optimizer.param_groups, lrs):
        group["lr"] = lr


def _scaled_optimizer_lrs(optimizer, scale):
    return [group["lr"] * scale for group in optimizer.param_groups]


def _set_param_grads(params, grads):
    for param, grad in zip(params, grads):
        if param.grad is None:
            param.grad = grad.detach().clone()
        else:
            param.grad.copy_(grad)


def _mgda_two_objective_grad(train_grads, adv_grads, eps=1e-12):
    diff = [train_grad - adv_grad for train_grad, adv_grad in zip(train_grads, adv_grads)]
    denom = dot_params(diff, diff)
    if denom.item() <= eps:
        gamma = 0.5
    else:
        adv_norm_sq = dot_params(adv_grads, adv_grads)
        train_adv_dot = dot_params(train_grads, adv_grads)
        gamma = ((adv_norm_sq - train_adv_dot) / denom).clamp(0.0, 1.0).item()

    step_grads = [
        gamma * train_grad.detach() + (1.0 - gamma) * adv_grad.detach()
        for train_grad, adv_grad in zip(train_grads, adv_grads)
    ]
    return step_grads, gamma


def _adv_forward(model, inputs):
    """Logits of the adversarial batch; in eval mode (fixed BatchNorm statistics) if the search asked for it."""
    if not getattr(model, "_adv_eval", False):
        return model(inputs)
    was_training = model.training
    model.eval()
    try:
        return model(inputs)
    finally:
        model.train(was_training)


def _make_candidate_model(search_model, direction, alpha):
    cand = copy.deepcopy(search_model)
    cand_params = [p for p in cand.parameters() if p.requires_grad]

    with torch.no_grad():
        for p, d in zip(cand_params, direction):
            p.add_(d, alpha=float(alpha))

    return cand, cand_params


def _eval_phi_and_derphi(
    search_model,
    loss_fn,
    adv_batch,
    direction,
    alpha,
    adv_temperature,
):
    adv_x, adv_y = adv_batch

    cand, cand_params = _make_candidate_model(search_model, direction, alpha)

    adv_logits = _adv_forward(cand, adv_x)
    adv_loss = loss_fn(adv_logits / adv_temperature, adv_y)
    with torch.no_grad():
        adv_loss_before_temperature = loss_fn(adv_logits.detach(), adv_y)

    grad_adv = torch.autograd.grad(
        adv_loss,
        cand_params,
        retain_graph=False,
        create_graph=False,
    )

    derphi = dot_params(grad_adv, direction).detach()

    return (
        float(adv_loss.detach().item()),
        float(derphi.item()),
        float(adv_loss_before_temperature.detach().item()),
        cand,
        cand_params,
    )


def weak_wolfe_line_search(
    search_model,
    loss_fn,
    train_batch,
    adv_batch,
    direction,
    phi0,
    derphi0,
    base_alpha,
    c1=1e-4,
    c2=0.9,
    max_iters=30,
    adv_temperature=1.0,
    grow_factor=2.0,
    max_alpha_factor=32.0,
    max_alpha=None,
    min_alpha_factor=1e-6,
    diagnostics=None,
    shrink_factor=None,
    geometric_bisection=False,
):
    """
    Weak Wolfe line search for phi(alpha) = L_adv(theta + alpha * d).

    From base_alpha, the step grows by grow_factor while Armijo holds and the curvature condition fails.
    While Armijo fails and no step has satisfied Armijo yet, it shrinks by shrink_factor (unset: halving,
    as the midpoint of [0, alpha]). Once bracketed, it bisects (geometric midpoint if geometric_bisection).
    Small factors try the steps closest to base_alpha first, so the accepted step stays near it.

    Conditions:
        phi(alpha) <= phi(0) + c1 * alpha * phi'(0)
        phi'(alpha) >= c2 * phi'(0)

    Assumes derphi0 < 0.
    """
    if diagnostics is None:
        diagnostics = {}

    train_x, train_y = train_batch

    phi0 = float(phi0)
    derphi0 = float(derphi0)
    base_alpha = float(base_alpha)

    diagnostics.update(
        weak_wolfe_used=True,
        weak_wolfe_alpha_low=0.0,
        weak_wolfe_alpha_high=None,
        weak_wolfe_phase=None,
        weak_wolfe_function_evaluations=0,
        weak_wolfe_gradient_evaluations=0,
        weak_wolfe_grow_factor=float(grow_factor),
        weak_wolfe_max_alpha_factor=float(max_alpha_factor),
        weak_wolfe_max_alpha=float(max_alpha) if max_alpha is not None else None,
        weak_wolfe_min_alpha_factor=float(min_alpha_factor),
        armijo_ever_satisfied=False,
        curvature_after_armijo_satisfied=False,
    )

    if base_alpha <= 0:
        diagnostics["failure_reason"] = "nonpositive_base_alpha"
        return None, diagnostics

    if derphi0 >= 0:
        diagnostics["failure_reason"] = "not_descent_direction_for_adv"
        return None, diagnostics

    alpha_min = base_alpha * float(min_alpha_factor)
    alpha_max = base_alpha * float(max_alpha_factor)
    if max_alpha is not None:
        alpha_max = min(alpha_max, float(max_alpha))
    if alpha_max <= 0:
        diagnostics["failure_reason"] = "nonpositive_max_alpha"
        return None, diagnostics
    alpha_min = min(alpha_min, alpha_max)

    alpha_low = 0.0
    alpha_high = None
    alpha = base_alpha

    best_alpha = None
    best_phi = phi0

    for i in range(max_iters):
        alpha = float(max(alpha, alpha_min))
        alpha = float(min(alpha, alpha_max))

        (
            phi_alpha,
            derphi_alpha,
            phi_alpha_before_temperature,
            cand,
            cand_params,
        ) = _eval_phi_and_derphi(
            search_model=search_model,
            loss_fn=loss_fn,
            adv_batch=adv_batch,
            direction=direction,
            alpha=alpha,
            adv_temperature=adv_temperature,
        )

        diagnostics["weak_wolfe_function_evaluations"] += 1
        diagnostics["weak_wolfe_gradient_evaluations"] += 1
        diagnostics["adv_evaluations"] = diagnostics.get("adv_evaluations", 0) + 1
        diagnostics["gradient_evaluations"] = (
            diagnostics.get("gradient_evaluations", 0) + 1
        )

        armijo = phi_alpha <= phi0 + c1 * alpha * derphi0
        curvature = derphi_alpha >= c2 * derphi0
        armijo_ever_satisfied = bool(
            diagnostics.get("armijo_ever_satisfied", False) or armijo
        )

        diagnostics.update(
            weak_wolfe_last_alpha=float(alpha),
            weak_wolfe_last_phi=float(phi_alpha),
            weak_wolfe_last_derphi=float(derphi_alpha),
            adv_loss_new=float(phi_alpha),
            adv_loss_new_before_temperature=float(phi_alpha_before_temperature),
            adv_loss_new_after_temperature=float(phi_alpha),
            adv_loss_new_temperature_delta=float(
                phi_alpha - phi_alpha_before_temperature
            ),
            adv_armijo_satisfied=bool(armijo),
            armijo_satisfied=bool(armijo),
            armijo_ever_satisfied=armijo_ever_satisfied,
            adv_curvature_satisfied=bool(curvature),
            curvature_satisfied=bool(curvature),
            backtracking_steps=i + 1,
        )

        if phi_alpha < best_phi:
            best_phi = phi_alpha
            best_alpha = alpha

        if armijo and curvature:
            train_loss_new = loss_fn(cand(train_x), train_y)
            train_slope_new = dot_params(
                torch.autograd.grad(
                    train_loss_new,
                    cand_params,
                    retain_graph=False,
                    create_graph=False,
                ),
                direction,
            ).detach()
            diagnostics["gradient_evaluations"] = (
                diagnostics.get("gradient_evaluations", 0) + 1
            )

            train_loss0 = diagnostics.get("train_loss")
            train_slope0 = diagnostics.get("train_slope0")
            if train_loss0 is None or train_slope0 is None:
                train_armijo = None
                train_curvature = None
            else:
                train_armijo = train_loss_new <= train_loss0 + c1 * alpha * train_slope0
                train_curvature = train_slope_new >= c2 * train_slope0

            diagnostics.update(
                satisfied=True,
                final_alpha=float(alpha),
                train_loss_new=float(train_loss_new.detach().item()),
                slope_new=float(derphi_alpha),
                adv_slope_new=float(derphi_alpha),
                train_slope_new=float(train_slope_new.item()),
                armijo_ever_satisfied=True,
                curvature_after_armijo_satisfied=True,
                train_armijo_satisfied=(
                    bool(train_armijo.item()) if train_armijo is not None else None
                ),
                train_curvature_satisfied=(
                    bool(train_curvature.item()) if train_curvature is not None else None
                ),
                failure_reason=None,
            )
            return alpha, diagnostics

        if not armijo:
            alpha_high = alpha
            diagnostics["weak_wolfe_phase"] = "shrink_armijo"
        else:
            alpha_low = alpha
            diagnostics["weak_wolfe_phase"] = "expand_curvature"

        diagnostics["weak_wolfe_alpha_low"] = float(alpha_low)
        diagnostics["weak_wolfe_alpha_high"] = (
            float(alpha_high) if alpha_high is not None else None
        )

        prev_alpha = alpha
        if alpha_high is None:
            alpha = min(alpha * grow_factor, alpha_max)
        elif alpha_low <= 0 and shrink_factor is not None:
            alpha = alpha_high * float(shrink_factor)
        elif geometric_bisection and alpha_low > 0:
            alpha = math.sqrt(alpha_low * alpha_high)
        else:
            alpha = 0.5 * (alpha_low + alpha_high)

        if abs(alpha - prev_alpha) <= 1e-15:
            break

    diagnostics.update(
        satisfied=False,
        final_alpha=None,
        weak_wolfe_best_alpha=float(best_alpha) if best_alpha is not None else None,
        weak_wolfe_best_phi=float(best_phi),
        failure_reason="weak_wolfe_not_found",
    )
    return None, diagnostics


def rule_line_search(
    search_model,
    loss_fn,
    adv_batch,
    direction,
    phi0,
    derphi0,
    base_alpha,
    rule,
    c1=1e-4,
    c2=0.9,
    goldstein_c=0.25,
    armijo_delta=0.5,
    bounds=None,
    max_iters=200,
    grow_factor=1.25,
    shrink_factor=0.8,
    min_alpha_factor=1e-4,
    max_alpha_factor=1e4,
    adv_temperature=1.0,
    diagnostics=None,
):
    """Step-size acceptance rules of the LNA draft for phi(alpha) = L_adv(theta + alpha * direction).

    direction = -d_k and derphi0 = phi'(0) = -a_k < 0. Rules:
      weak       phi(a) <= phi0 + c1 a phi'(0) and phi'(a) >= c2 phi'(0)                      (W, BW with bounds)
      strong     the weak conditions and |phi'(a)| <= c2 |phi'(0)|                               (SW)
      goldstein  phi0 + (1-c) a phi'(0) <= phi(a) <= phi0 + c a phi'(0), c = goldstein_c < 1/2  (G, BG with bounds)
      armijo     backtracking from bounds[1]: bounds[1], delta bounds[1], ... ; first Armijo (c1)  (AB)
      armijo_bounded  the same, but only steps >= bounds[0]                                      (AW)
      exact      approximate minimiser of phi on [0, inf): expand, then golden section          (E)
    weak/strong/goldstein search from base_alpha by x grow / x shrink steps and geometric bisection, within
    bounds if given (bounded rules) or within [min_alpha_factor, max_alpha_factor] x base_alpha otherwise.
    Returns (alpha or None, diagnostics); None means no step was accepted (the caller falls back).
    """
    if diagnostics is None:
        diagnostics = {}
    phi0 = float(phi0)
    derphi0 = float(derphi0)
    diagnostics.update(search_rule=rule, rule_evaluations=0)

    def evaluate(alpha):
        phi, derphi, phi_raw, _, _ = _eval_phi_and_derphi(
            search_model=search_model,
            loss_fn=loss_fn,
            adv_batch=adv_batch,
            direction=direction,
            alpha=alpha,
            adv_temperature=adv_temperature,
        )
        diagnostics["rule_evaluations"] += 1
        diagnostics["adv_evaluations"] = diagnostics.get("adv_evaluations", 0) + 1
        return phi, derphi

    def accept(alpha, phi, derphi):
        diagnostics.update(
            satisfied=True,
            final_alpha=float(alpha),
            adv_loss_new=float(phi),
            adv_slope_new=float(derphi),
            failure_reason=None,
        )
        return float(alpha), diagnostics

    def fail(reason):
        diagnostics.update(satisfied=False, final_alpha=None, failure_reason=reason)
        return None, diagnostics

    if rule == "never":
        return fail("never_accept")
    if derphi0 >= 0:
        return fail("not_descent_direction_for_adv")
    if rule in ("armijo", "armijo_bounded"):
        if bounds is None:
            raise ValueError(f"The {rule} rule needs --wolfe_bounds (its start is the upper bound).")
        low, high = float(bounds[0]), float(bounds[1])
        alpha = high
        for _ in range(int(max_iters)):
            if rule == "armijo_bounded" and alpha < low * (1 - 1e-12):
                return fail("no_armijo_step_in_bounds")
            phi, derphi = evaluate(alpha)
            if phi <= phi0 + c1 * alpha * derphi0:
                return accept(alpha, phi, derphi)
            alpha *= float(armijo_delta)
        return fail("armijo_not_found")

    if rule == "exact":
        # Expand from base_alpha while phi decreases, then golden-section search on the bracket.
        lo, mid = 0.0, float(base_alpha)
        phi_mid, derphi_mid = evaluate(mid)
        if phi_mid >= phi0:
            hi = mid
            mid = None
            for _ in range(60):
                trial = hi * 0.5
                phi_t, derphi_t = evaluate(trial)
                if phi_t < phi0:
                    mid, phi_mid, derphi_mid = trial, phi_t, derphi_t
                    break
                hi = trial
            if mid is None:
                return fail("exact_no_decrease")
        else:
            hi = None
            for _ in range(60):
                trial = mid * 2.0
                phi_t, derphi_t = evaluate(trial)
                if phi_t >= phi_mid:
                    hi = trial
                    break
                lo, mid, phi_mid, derphi_mid = mid, trial, phi_t, derphi_t
            if hi is None:
                return accept(mid, phi_mid, derphi_mid)
        golden = (math.sqrt(5.0) - 1.0) / 2.0
        a, b = lo, hi
        best = (mid, phi_mid, derphi_mid)
        x1 = b - golden * (b - a)
        x2 = a + golden * (b - a)
        f1, d1 = evaluate(x1)
        f2, d2 = evaluate(x2)
        for _ in range(int(min(max_iters, 40))):
            if f1 <= f2:
                b, x2, f2, d2 = x2, x1, f1, d1
                x1 = b - golden * (b - a)
                f1, d1 = evaluate(x1)
            else:
                a, x1, f1, d1 = x1, x2, f2, d2
                x2 = a + golden * (b - a)
                f2, d2 = evaluate(x2)
            if (b - a) <= 1e-6 * max(b, 1e-12):
                break
        for cand in ((x1, f1, d1), (x2, f2, d2)):
            if cand[1] < best[1]:
                best = cand
        return accept(*best)

    if rule not in ("weak", "strong", "goldstein"):
        raise ValueError(f"Unknown line-search rule: {rule}")
    if bounds is not None:
        low, high = float(bounds[0]), float(bounds[1])
    else:
        low, high = float(base_alpha) * min_alpha_factor, float(base_alpha) * max_alpha_factor
    c_upper = goldstein_c if rule == "goldstein" else c1
    alpha = min(max(float(base_alpha), low), high)
    bracket_low, bracket_high = None, None
    for _ in range(int(max_iters)):
        phi, derphi = evaluate(alpha)
        upper_ok = phi <= phi0 + c_upper * alpha * derphi0
        if rule == "goldstein":
            lower_ok = phi >= phi0 + (1.0 - goldstein_c) * alpha * derphi0
            if upper_ok and lower_ok:
                return accept(alpha, phi, derphi)
            too_big = not upper_ok
        else:
            curvature_ok = derphi >= c2 * derphi0
            overshoot = rule == "strong" and derphi > -c2 * derphi0
            if upper_ok and curvature_ok and not overshoot:
                return accept(alpha, phi, derphi)
            too_big = (not upper_ok) or overshoot
        if too_big:
            bracket_high = alpha
        else:
            bracket_low = alpha
        previous = alpha
        if bracket_high is None:
            alpha = min(alpha * grow_factor, high)
        elif bracket_low is None:
            alpha = max(bracket_high * shrink_factor, low)
        else:
            alpha = math.sqrt(bracket_low * bracket_high)
        if abs(alpha - previous) <= 1e-15 * max(previous, 1e-30):
            break
    return fail("rule_not_found_in_bounds" if bounds is not None else "rule_not_found")


def _fallback_learning_rate(rule, beta, power, j, horizon=None):
    """Predetermined fallback learning rate eta_j of the LNA draft (j = 1, 2, ...).

    horizon is the number n of search steps in the run; the cosine and linear rules anneal beta to 0 over it.
    """
    j = int(j)
    if j < 1:
        raise ValueError("The fallback index j starts at 1.")
    beta = float(beta)
    if rule == "const":
        return beta
    if rule == "linear":
        if horizon is None or int(horizon) < 1:
            raise ValueError("The linear fallback rule needs the number of search steps.")
        return beta * max(0.0, 1.0 - (j - 1) / int(horizon))
    if rule == "cosine":
        if horizon is None or int(horizon) < 1:
            raise ValueError("The cosine fallback rule needs the number of search steps.")
        return beta * 0.5 * (1.0 + math.cos(math.pi * min(j - 1, int(horizon)) / int(horizon)))
    if rule == "invsqrt":
        return beta / math.sqrt(j)
    if rule == "inv":
        return beta / j
    if rule == "invpow":
        if power is None or float(power) <= 0:
            raise ValueError("--wolfe_fallback_power must be > 0 for the invpow rule.")
        return beta / j ** float(power)
    if rule == "zero":
        return 0.0
    if rule == "geometric":
        # (b) of the corollary: beta * rho^j with rho = power in (0, 1).
        if power is None or not 0 < float(power) < 1:
            raise ValueError("--wolfe_fallback_power must be in (0, 1) for the geometric rule (it is rho).")
        return beta * float(power) ** j
    if rule == "step":
        # (g) of the corollary: three equal stages of the search period with beta, beta/10, beta/100.
        if horizon is None or int(horizon) < 1:
            raise ValueError("The step fallback rule needs the number of search steps.")
        stage = min(2, (3 * (j - 1)) // int(horizon))
        return beta / 10.0**stage
    raise ValueError(f"Unknown fallback rule: {rule}")


def _bounded_wolfe_alpha(raw_alpha, reference_alpha, scheduler_alpha, diagnostics, args):
    raw_alpha = float(raw_alpha)
    reference_alpha = float(reference_alpha)
    scheduler_alpha = float(scheduler_alpha)
    scheduler_cap_enabled = bool(getattr(args, "wolfe_scheduler_cap", True))
    scheduler_cap = (
        scheduler_alpha if scheduler_cap_enabled and scheduler_alpha > 0 else None
    )

    def _apply_scheduler_cap(alpha):
        alpha = float(alpha)
        if scheduler_cap is None:
            return alpha
        return min(alpha, scheduler_cap)

    previous_lr_fallback = bool(diagnostics.get("previous_lr_fallback", False))
    diagnostics.update(
        raw_alpha=raw_alpha,
        stabilized_alpha=raw_alpha,
        lr_reference_alpha=reference_alpha,
        lr_scheduler_alpha=scheduler_alpha,
        lr_lower_bound=None,
        lr_upper_bound=float(scheduler_cap) if scheduler_cap is not None else None,
        lr_clipped=False,
        lr_smoothed=False,
        recovered_alpha=previous_lr_fallback,
        previous_lr_fallback=previous_lr_fallback,
        step_skipped=raw_alpha <= 0,
    )
    if previous_lr_fallback:
        bounded_alpha = _apply_scheduler_cap(raw_alpha)
        diagnostics.update(
            stabilized_alpha=float(bounded_alpha),
            lr_clipped=abs(bounded_alpha - raw_alpha) > 1e-15,
            step_skipped=bounded_alpha <= 0,
        )
        return bounded_alpha

    if raw_alpha <= 0:
        fallback_alpha = reference_alpha if reference_alpha > 0 else scheduler_alpha
        bounded_fallback = _apply_scheduler_cap(fallback_alpha)
        diagnostics.update(
            stabilized_alpha=float(bounded_fallback),
            lr_clipped=abs(bounded_fallback - fallback_alpha) > 1e-15,
            recovered_alpha=bounded_fallback > 0,
            previous_lr_fallback=bounded_fallback > 0,
            step_skipped=bounded_fallback <= 0,
        )
        return bounded_fallback

    if not getattr(args, "wolfe_stabilize", True):
        bounded_alpha = _apply_scheduler_cap(raw_alpha)
        diagnostics.update(
            stabilized_alpha=float(bounded_alpha),
            lr_clipped=abs(bounded_alpha - raw_alpha) > 1e-15,
            step_skipped=bounded_alpha <= 0,
        )
        return bounded_alpha

    anchor = reference_alpha if reference_alpha > 0 else scheduler_alpha
    if anchor <= 0:
        return raw_alpha

    min_factor = max(float(getattr(args, "wolfe_lr_min_factor", 0.0)), 0.0)
    max_factor = max(float(getattr(args, "wolfe_lr_max_factor", 0.0)), 0.0)
    min_lr = max(float(getattr(args, "wolfe_min_lr", 0.0)), 0.0)
    lower_bound = max(min_lr, anchor * min_factor)
    if scheduler_cap is not None:
        lower_bound = min(lower_bound, scheduler_cap)
    upper_bound = anchor * max_factor if max_factor > 0 else scheduler_cap
    if scheduler_cap is not None:
        upper_bound = min(upper_bound, scheduler_cap)
    if upper_bound is not None:
        upper_bound = max(upper_bound, lower_bound)

    candidate = raw_alpha
    bounded_alpha = max(candidate, lower_bound)
    if upper_bound is not None:
        bounded_alpha = min(bounded_alpha, upper_bound)
    lr_clipped = abs(bounded_alpha - candidate) > 1e-15
    if bounded_alpha <= 0:
        diagnostics.update(
            stabilized_alpha=0.0,
            lr_lower_bound=float(lower_bound),
            lr_upper_bound=float(upper_bound) if upper_bound is not None else None,
            lr_clipped=lr_clipped,
            lr_smoothed=False,
            recovered_alpha=False,
            step_skipped=True,
        )
        return 0.0

    ema = float(getattr(args, "wolfe_lr_ema", 0.0))
    ema = min(max(ema, 0.0), 1.0)
    stabilized_alpha = bounded_alpha
    lr_smoothed = False
    if ema > 0 and reference_alpha > 0:
        stabilized_alpha = ema * reference_alpha + (1.0 - ema) * bounded_alpha
        stabilized_alpha = max(stabilized_alpha, lower_bound)
        if upper_bound is not None:
            stabilized_alpha = min(stabilized_alpha, upper_bound)
        lr_smoothed = abs(stabilized_alpha - bounded_alpha) > 1e-15

    diagnostics.update(
        stabilized_alpha=float(stabilized_alpha),
        lr_lower_bound=float(lower_bound),
        lr_upper_bound=float(upper_bound) if upper_bound is not None else None,
        lr_clipped=lr_clipped,
        lr_smoothed=lr_smoothed,
        recovered_alpha=False,
        step_skipped=stabilized_alpha <= 0,
    )
    return stabilized_alpha


def renewal_wolfecondition_stepsize(
    model,
    loss_fn,
    base_alpha,
    train_batch=None,
    adv_batch=None,
    c1=1e-4,
    c2=0.9,
    rho=0.5,
    max_iters=10,
    return_stats=False,
    use_mgda=False,
    adv_temperature=1.0,
    max_alpha=None,
    direction_fn=None,
    grow_factor=2.0,
    max_alpha_factor=32.0,
    min_alpha_factor=1e-2,
    shrink_factor=None,
    geometric_bisection=False,
    rule=None,
    rule_settings=None,
    adv_eval=False,
    adv_buffers=None,
):
    """adv_eval evaluates the adversarial loss in eval mode with the BatchNorm statistics the model has at the
    search (they stay fixed during the search); otherwise in train mode with the statistics of the adversarial batch.
    rule, if given, selects an acceptance rule of rule_line_search (rule_settings: its keyword settings);
    unset keeps the weak Wolfe search below. direction_fn, if given, maps the minibatch gradient to the update direction d_k that the optimizer
    will apply per unit learning rate (momentum, weight decay). The search then tests the step along -d_k,
    so the tested step is the applied one, and does not require -d_k to descend the training loss."""
    if adv_batch is None:
        raise ValueError("adv_batch must be provided.")
    if train_batch is None:
        raise ValueError("train_batch must be provided.")
    rho = float(rho)
    if not 0 < rho < 1:
        raise ValueError("rho must be in the open interval (0, 1).")
    max_iters = max(int(max_iters), 1)
    adv_temperature = float(adv_temperature)
    if adv_temperature <= 0:
        raise ValueError("adv_temperature must be positive.")
    max_alpha = max(float(max_alpha), 0.0) if max_alpha is not None else None

    def _finish(alpha, step_grads, diagnostics):
        if max_alpha is not None:
            alpha = min(float(alpha), max_alpha)
            diagnostics["final_alpha"] = float(alpha)
        if return_stats:
            return alpha, step_grads, diagnostics
        return alpha, step_grads

    train_x, train_y = train_batch
    adv_x, adv_y = adv_batch

    diagnostics = dict(
        base_alpha=float(base_alpha),
        initial_alpha=float(base_alpha),
        final_alpha=float(base_alpha),
        rho=rho,
        max_iters=max_iters,
        train_loss=None,
        adv_loss=None,
        adv_loss_before_temperature=None,
        adv_loss_after_temperature=None,
        adv_loss_temperature_delta=None,
        train_loss_new=None,
        adv_loss_new=None,
        adv_loss_new_before_temperature=None,
        adv_loss_new_after_temperature=None,
        adv_loss_new_temperature_delta=None,
        grad_train_norm=None,
        grad_adv_norm=None,
        grad_cos_sim=None,
        grad_dot_product=None,
        mgda_gamma=None,
        train_slope0=None,
        adv_slope0=None,
        slope0=None,
        train_slope_new=None,
        adv_slope_new=None,
        slope_new=None,
        train_slope0_negative=False,
        adv_slope0_negative=False,
        slope0_negative=False,
        armijo_satisfied=False,
        train_armijo_satisfied=None,
        adv_armijo_satisfied=False,
        curvature_satisfied=False,
        train_curvature_satisfied=None,
        adv_curvature_satisfied=False,
        satisfied=False,
        failure_reason=None,
        adv_temperature=adv_temperature,
        raw_alpha=None,
        stabilized_alpha=None,
        lr_reference_alpha=None,
        lr_scheduler_alpha=None,
        lr_lower_bound=None,
        lr_upper_bound=None,
        lr_clipped=False,
        lr_smoothed=False,
        recovered_alpha=False,
        previous_lr_fallback=False,
        step_skipped=False,
        backtracking_steps=max_iters,
        adv_evaluations=0,
        gradient_evaluations=0,
        weak_wolfe_used=False,
        weak_wolfe_alpha_low=None,
        weak_wolfe_alpha_high=None,
        weak_wolfe_phase=None,
        weak_wolfe_function_evaluations=0,
        weak_wolfe_gradient_evaluations=0,
        weak_wolfe_best_alpha=None,
        weak_wolfe_best_phi=None,
        weak_wolfe_last_alpha=None,
        weak_wolfe_last_phi=None,
        weak_wolfe_last_derphi=None,
        weak_wolfe_grow_factor=None,
        weak_wolfe_max_alpha_factor=None,
        weak_wolfe_max_alpha=None,
        weak_wolfe_min_alpha_factor=None,
        armijo_ever_satisfied=False,
        curvature_after_armijo_satisfied=False,
    )
    if base_alpha <= 0:
        diagnostics["final_alpha"] = 0.0
        diagnostics["failure_reason"] = "nonpositive_base_alpha"
        diagnostics["backtracking_steps"] = 0
        return _finish(0.0, None, diagnostics)

    # Work on a copy so line-search probes do not perturb batchnorm state or weights.
    search_model = copy.deepcopy(model)
    search_params = [p for p in search_model.parameters() if p.requires_grad]
    if not search_params:
        diagnostics["failure_reason"] = "empty_params"
        diagnostics["final_alpha"] = float(base_alpha)
        diagnostics["previous_lr_fallback"] = base_alpha > 0
        diagnostics["recovered_alpha"] = base_alpha > 0
        diagnostics["step_skipped"] = base_alpha <= 0
        diagnostics["backtracking_steps"] = 0
        return _finish(base_alpha, None, diagnostics)

    # Evaluate both losses for diagnostics and optional MGDA.
    if adv_eval:
        # The adversarial loss uses the statistics of the model being trained (adv_buffers if given, e.g. those
        # from before the current minibatch), fixed during the search. The training forward runs on copies of the
        # buffers, so it does not change them.
        if adv_buffers is not None:
            with torch.no_grad():
                for buffer, saved in zip(search_model.buffers(), adv_buffers):
                    buffer.copy_(saved)
        search_model._adv_eval = True
        state = dict(search_model.named_parameters())
        state.update({name: buffer.detach().clone() for name, buffer in search_model.named_buffers()})
        train_logits = torch.func.functional_call(search_model, state, (train_x,))
    else:
        train_logits = search_model(train_x)
    train_loss = loss_fn(train_logits, train_y)
    adv_logits = _adv_forward(search_model, adv_x)
    adv_loss = loss_fn(adv_logits / adv_temperature, adv_y)
    with torch.no_grad():
        adv_loss_before_temperature = loss_fn(adv_logits.detach(), adv_y)
    adv_loss_value = float(adv_loss.detach().item())
    adv_loss_before_temperature_value = float(
        adv_loss_before_temperature.detach().item()
    )
    grad_train = torch.autograd.grad(
        train_loss,
        search_params,
        retain_graph=True,
        create_graph=False,
    )
    grad_adv = torch.autograd.grad(
        adv_loss,
        search_params,
        retain_graph=False,
        create_graph=False,
    )
    grad_train = [g.detach() for g in grad_train]
    grad_adv = [g.detach() for g in grad_adv]

    grad_train_flat = flatten_params(grad_train)
    grad_adv_flat = flatten_params(grad_adv)
    grad_train_norm = torch.linalg.vector_norm(grad_train_flat)
    grad_adv_norm = torch.linalg.vector_norm(grad_adv_flat)
    grad_cos_sim = F.cosine_similarity(grad_train_flat, grad_adv_flat, dim=0)
    grad_dot_product = torch.dot(grad_train_flat, grad_adv_flat)

    # By default step on the training gradient and require positive
    # train/adversarial dot product so this is also an adversarial descent step.
    if use_mgda:
        step_grads, mgda_gamma = _mgda_two_objective_grad(grad_train, grad_adv)
    else:
        step_grads = [g.detach() for g in grad_train]
        mgda_gamma = None
    if direction_fn is not None:
        direction = [-d.detach() for d in direction_fn(step_grads)]
    else:
        direction = [-g.detach() for g in step_grads]
    direction_norm = torch.linalg.vector_norm(flatten_params(direction))

    train_slope0 = dot_params(grad_train, direction).detach()
    adv_slope0 = dot_params(grad_adv, direction).detach()
    eps = 1e-12
    # cos of the angle between grad L_adv and the update direction d_k = -direction.
    direction_cos = (
        float((-adv_slope0 / (grad_adv_norm * direction_norm)).item())
        if float(grad_adv_norm.item()) > 0 and float(direction_norm.item()) > 0
        else 0.0
    )
    diagnostics.update(
        train_loss=float(train_loss.detach().item()),
        adv_loss=adv_loss_value,
        adv_loss_before_temperature=adv_loss_before_temperature_value,
        adv_loss_after_temperature=adv_loss_value,
        adv_loss_temperature_delta=(
            adv_loss_value - adv_loss_before_temperature_value
        ),
        grad_train_norm=float(grad_train_norm.item()),
        grad_adv_norm=float(grad_adv_norm.item()),
        grad_cos_sim=float(grad_cos_sim.item()),
        grad_dot_product=float(grad_dot_product.item()),
        mgda_gamma=float(mgda_gamma) if mgda_gamma is not None else None,
        train_slope0=float(train_slope0.item()),
        adv_slope0=float(adv_slope0.item()),
        slope0=float(adv_slope0.item()),
        train_slope0_negative=bool(train_slope0.item() < 0),
        adv_slope0_negative=bool(adv_slope0.item() < 0),
        slope0_negative=bool(adv_slope0.item() < 0),
        direction_norm=float(direction_norm.item()),
        direction_cos=direction_cos,
        dot_condition_satisfied=bool(adv_slope0.item() < -eps),
        adv_evaluations=1,
        gradient_evaluations=2,
    )

    if direction_fn is None and train_slope0.item() >= -eps:
        diagnostics.update(
            final_alpha=float(base_alpha),
            failure_reason="not_descent_direction_for_train",
            previous_lr_fallback=base_alpha > 0,
            recovered_alpha=base_alpha > 0,
            step_skipped=base_alpha <= 0,
            backtracking_steps=0,
        )
        return _finish(base_alpha, step_grads, diagnostics)

    if adv_slope0.item() >= -eps:
        diagnostics.update(
            final_alpha=float(base_alpha),
            failure_reason="not_descent_direction_for_adv",
            previous_lr_fallback=base_alpha > 0,
            recovered_alpha=base_alpha > 0,
            step_skipped=base_alpha <= 0,
            backtracking_steps=0,
        )
        return _finish(base_alpha, step_grads, diagnostics)

    if rule is not None:
        settings = dict(rule_settings or {})
        ratio_r = settings.pop("ratio_r", None)
        if ratio_r is not None and float(direction_norm.item()) < float(ratio_r) * float(grad_adv_norm.item()):
            diagnostics.update(
                final_alpha=float(base_alpha),
                failure_reason="ratio_condition",
                previous_lr_fallback=base_alpha > 0,
                satisfied=False,
            )
            return _finish(base_alpha, step_grads, diagnostics)
        alpha_star, diagnostics = rule_line_search(
            search_model=search_model,
            loss_fn=loss_fn,
            adv_batch=adv_batch,
            direction=direction,
            phi0=adv_loss_value,
            derphi0=float(adv_slope0.item()),
            base_alpha=base_alpha,
            rule=rule,
            c1=c1,
            c2=c2,
            max_iters=max_iters,
            adv_temperature=adv_temperature,
            diagnostics=diagnostics,
            **settings,
        )
        if alpha_star is not None and alpha_star > 0 and diagnostics.get("satisfied", False):
            return _finish(alpha_star, step_grads, diagnostics)
        diagnostics.update(
            final_alpha=float(base_alpha),
            previous_lr_fallback=base_alpha > 0,
            recovered_alpha=base_alpha > 0,
            step_skipped=base_alpha <= 0,
        )
        return _finish(base_alpha, step_grads, diagnostics)
    alpha_star, diagnostics = weak_wolfe_line_search(
        search_model=search_model,
        loss_fn=loss_fn,
        train_batch=train_batch,
        adv_batch=adv_batch,
        direction=direction,
        phi0=adv_loss_value,
        derphi0=float(adv_slope0.item()),
        base_alpha=base_alpha,
        c1=c1,
        c2=c2,
        max_iters=max_iters,
        adv_temperature=adv_temperature,
        grow_factor=grow_factor,
        max_alpha_factor=max_alpha_factor,
        max_alpha=max_alpha,
        min_alpha_factor=min_alpha_factor,
        diagnostics=diagnostics,
        shrink_factor=shrink_factor,
        geometric_bisection=geometric_bisection,
    )

    if (
        alpha_star is not None
        and alpha_star > 0
        and diagnostics.get("satisfied", False)
    ):
        return _finish(alpha_star, step_grads, diagnostics)

    diagnostics.update(
        final_alpha=float(base_alpha),
        previous_lr_fallback=base_alpha > 0,
        recovered_alpha=base_alpha > 0,
        step_skipped=base_alpha <= 0,
    )
    return _finish(base_alpha, step_grads, diagnostics)


def _rate_or_none(numerator, denominator):
    if denominator <= 0:
        return None
    return numerator / denominator


def _wolfe_flag(item, key, default=False):
    value = item.get(key, default)
    return False if value is None else bool(value)


def _wolfe_epoch_condition_rates(wolfe_batch_stats):
    if not wolfe_batch_stats:
        return {}

    total_batches = len(wolfe_batch_stats)

    def _dot_satisfied(item):
        return _wolfe_flag(item, "dot_condition_satisfied")

    def _armijo_after_dot(item):
        armijo_default = item.get("armijo_satisfied", False)
        return _dot_satisfied(item) and _wolfe_flag(
            item, "armijo_ever_satisfied", armijo_default
        )

    def _curvature_after_dot_armijo(item):
        curvature_default = item.get("satisfied", False)
        return _armijo_after_dot(item) and _wolfe_flag(
            item, "curvature_after_armijo_satisfied", curvature_default
        )

    dot_batches = sum(1 for item in wolfe_batch_stats if _dot_satisfied(item))
    armijo_batches = sum(1 for item in wolfe_batch_stats if _armijo_after_dot(item))
    curvature_batches = sum(
        1 for item in wolfe_batch_stats if _curvature_after_dot_armijo(item)
    )
    new_lr_batches = sum(
        1 for item in wolfe_batch_stats if _wolfe_flag(item, "satisfied")
    )
    update_lrs = [
        float(item["final_alpha"])
        for item in wolfe_batch_stats
        if item.get("final_alpha") is not None
        and isinstance(item.get("final_alpha"), (int, float))
        and not isinstance(item.get("final_alpha"), bool)
        and not _wolfe_flag(item, "step_skipped")
        and float(item["final_alpha"]) > 0
    ]

    return {
        "total_batches": total_batches,
        "dot_batches": dot_batches,
        "armijo_batches": armijo_batches,
        "curvature_batches": curvature_batches,
        "new_lr_batches": new_lr_batches,
        "update_lr_batches": len(update_lrs),
        "wolfe_dot_condition_rate": _rate_or_none(dot_batches, total_batches),
        "wolfe_armijo_given_dot_rate": _rate_or_none(armijo_batches, dot_batches),
        "wolfe_curvature_given_dot_armijo_rate": _rate_or_none(
            curvature_batches, armijo_batches
        ),
        "wolfe_new_lr_found_rate": _rate_or_none(new_lr_batches, total_batches),
        "wolfe_update_lr_min": min(update_lrs) if update_lrs else None,
        "wolfe_update_lr_max": max(update_lrs) if update_lrs else None,
    }


def _append_wolfe_epoch_stats(stats, wolfe_batch_stats):
    if not wolfe_batch_stats:
        return {}

    condition_rates = _wolfe_epoch_condition_rates(wolfe_batch_stats)

    def _mean(key):
        vals = [
            item[key]
            for item in wolfe_batch_stats
            if item.get(key) is not None and isinstance(item.get(key), (bool, int, float))
        ]
        if not vals:
            return None
        return sum(float(val) for val in vals) / len(vals)

    def _total(key):
        vals = [
            item[key]
            for item in wolfe_batch_stats
            if item.get(key) is not None and isinstance(item.get(key), (bool, int, float))
        ]
        return sum(float(val) for val in vals) if vals else None

    stats["wolfe_batches"].append(len(wolfe_batch_stats))
    for stat_key in (
        "wolfe_dot_condition_rate",
        "wolfe_armijo_given_dot_rate",
        "wolfe_curvature_given_dot_armijo_rate",
        "wolfe_new_lr_found_rate",
        "wolfe_update_lr_min",
        "wolfe_update_lr_max",
    ):
        value = condition_rates.get(stat_key)
        if value is not None:
            stats[stat_key].append(value)
    for stat_key, source_key in {
        "wolfe_dot_condition_batches": "dot_batches",
        "wolfe_armijo_after_dot_batches": "armijo_batches",
        "wolfe_curvature_after_dot_armijo_batches": "curvature_batches",
        "wolfe_new_lr_found_batches": "new_lr_batches",
        "wolfe_update_lr_batches": "update_lr_batches",
    }.items():
        stats[stat_key].append(condition_rates[source_key])
    scalar_means = {
        "wolfe_alpha": "final_alpha",
        "wolfe_raw_alpha": "raw_alpha",
        "wolfe_stabilized_alpha": "stabilized_alpha",
        "wolfe_base_alpha": "base_alpha",
        "wolfe_initial_alpha": "initial_alpha",
        "wolfe_rho": "rho",
        "wolfe_max_iters": "max_iters",
        "wolfe_weak_used_rate": "weak_wolfe_used",
        "wolfe_weak_alpha_low": "weak_wolfe_alpha_low",
        "wolfe_weak_alpha_high": "weak_wolfe_alpha_high",
        "wolfe_weak_best_alpha": "weak_wolfe_best_alpha",
        "wolfe_weak_best_phi": "weak_wolfe_best_phi",
        "wolfe_weak_last_alpha": "weak_wolfe_last_alpha",
        "wolfe_weak_last_phi": "weak_wolfe_last_phi",
        "wolfe_weak_last_derphi": "weak_wolfe_last_derphi",
        "wolfe_weak_grow_factor": "weak_wolfe_grow_factor",
        "wolfe_weak_max_alpha_factor": "weak_wolfe_max_alpha_factor",
        "wolfe_weak_max_alpha": "weak_wolfe_max_alpha",
        "wolfe_weak_min_alpha_factor": "weak_wolfe_min_alpha_factor",
        "wolfe_lr_reference_alpha": "lr_reference_alpha",
        "wolfe_lr_scheduler_alpha": "lr_scheduler_alpha",
        "wolfe_lr_lower_bound": "lr_lower_bound",
        "wolfe_lr_upper_bound": "lr_upper_bound",
        "wolfe_adv_temperature": "adv_temperature",
        "wolfe_l_n": "train_loss",
        "wolfe_l_adv": "adv_loss",
        "wolfe_l_adv_before_temperature": "adv_loss_before_temperature",
        "wolfe_l_adv_after_temperature": "adv_loss_after_temperature",
        "wolfe_l_adv_temperature_delta": "adv_loss_temperature_delta",
        "wolfe_l_adv_new": "adv_loss_new",
        "wolfe_l_adv_new_before_temperature": "adv_loss_new_before_temperature",
        "wolfe_l_adv_new_after_temperature": "adv_loss_new_after_temperature",
        "wolfe_l_adv_new_temperature_delta": "adv_loss_new_temperature_delta",
        "wolfe_grad_train_norm": "grad_train_norm",
        "wolfe_grad_adv_norm": "grad_adv_norm",
        "wolfe_grad_cos_sim": "grad_cos_sim",
        "wolfe_mgda_gamma": "mgda_gamma",
        "wolfe_slope0": "slope0",
        "wolfe_slope_new": "slope_new",
        "wolfe_train_slope0": "train_slope0",
        "wolfe_train_slope_new": "train_slope_new",
        "wolfe_adv_slope0": "adv_slope0",
        "wolfe_adv_slope_new": "adv_slope_new",
        "wolfe_satisfied_rate": "satisfied",
        "wolfe_armijo_rate": "armijo_satisfied",
        "wolfe_armijo_ever_rate": "armijo_ever_satisfied",
        "wolfe_train_armijo_rate": "train_armijo_satisfied",
        "wolfe_adv_armijo_rate": "adv_armijo_satisfied",
        "wolfe_curvature_rate": "curvature_satisfied",
        "wolfe_curvature_after_armijo_rate": "curvature_after_armijo_satisfied",
        "wolfe_train_curvature_rate": "train_curvature_satisfied",
        "wolfe_adv_curvature_rate": "adv_curvature_satisfied",
        "wolfe_slope0_negative_rate": "slope0_negative",
        "wolfe_train_slope0_negative_rate": "train_slope0_negative",
        "wolfe_adv_slope0_negative_rate": "adv_slope0_negative",
        "wolfe_lr_clipped_rate": "lr_clipped",
        "wolfe_lr_smoothed_rate": "lr_smoothed",
        "wolfe_recovered_alpha_rate": "recovered_alpha",
        "wolfe_previous_lr_fallback_rate": "previous_lr_fallback",
        "wolfe_step_skipped_rate": "step_skipped",
        "wolfe_dot_condition_satisfied_rate": "dot_condition_satisfied",
        "wolfe_backtracking_steps": "backtracking_steps",
    }
    for stat_key, source_key in scalar_means.items():
        value = _mean(source_key)
        if value is not None:
            stats[stat_key].append(value)

    for stat_key, source_key in {
        "wolfe_total_backtracking_steps": "backtracking_steps",
        "wolfe_adv_evaluations": "adv_evaluations",
        "wolfe_gradient_evaluations": "gradient_evaluations",
        "wolfe_weak_function_evaluations": "weak_wolfe_function_evaluations",
        "wolfe_weak_gradient_evaluations": "weak_wolfe_gradient_evaluations",
    }.items():
        value = _total(source_key)
        if value is not None:
            stats[stat_key].append(value)

    return condition_rates


def _format_optional_rate(value):
    return "n/a" if value is None else f"{value:6.2%}"


def _format_optional_lr(value):
    return "n/a" if value is None else f"{value:.8g}"


def _log_wolfe_epoch_condition_rates(epoch, rates):
    if not rates:
        return

    dot_rate = rates.get("wolfe_dot_condition_rate")
    armijo_rate = rates.get("wolfe_armijo_given_dot_rate")
    curvature_rate = rates.get("wolfe_curvature_given_dot_armijo_rate")
    new_lr_rate = rates.get("wolfe_new_lr_found_rate")
    update_lr_min = rates.get("wolfe_update_lr_min")
    update_lr_max = rates.get("wolfe_update_lr_max")
    total_batches = rates.get("total_batches", 0)
    new_lr_batches = rates.get("new_lr_batches", 0)
    update_lr_batches = rates.get("update_lr_batches", 0)

    print(
        f"Epoch: {epoch:<3}| Wolfe condition rates | "
        f"dot: {_format_optional_rate(dot_rate)} | "
        f"Armijo|dot: {_format_optional_rate(armijo_rate)} | "
        f"curvature|dot+Armijo: {_format_optional_rate(curvature_rate)} | "
        f"lr satisfied: {_format_optional_rate(new_lr_rate)} "
        f"({new_lr_batches}/{total_batches} batches) | "
        f"update lr: {_format_optional_lr(update_lr_min)}-"
        f"{_format_optional_lr(update_lr_max)} "
        f"({update_lr_batches}/{total_batches} updates)"
    )
