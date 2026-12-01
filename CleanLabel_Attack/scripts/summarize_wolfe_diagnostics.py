"""Summarize --diagnostics_dir outputs: per run, per condition and between conditions.

Pair-level uncertainty treats the poison key as the sampling unit, since runs of one poison
are not independent.
"""

import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forest.run_store import RunStore  # noqa: E402

W, S1, S2, O, UP, UDOWN, NO_MOVE = range(7)
NAMES = {W: "W", S1: "S1", S2: "S2", O: "O", UP: "U+", UDOWN: "U-", NO_MOVE: "N"}


def summarize_run(arrays, meta, from_epoch=0, eta=0.1):
    """Return theory quantities of one run over the steps from from_epoch."""
    keep = (arrays["epoch"] >= from_epoch) & (arrays["step_type"] >= 0)
    kinds = arrays["step_type"][keep]
    phi_before = arrays["phi_before"][keep]
    phi_after = arrays["phi_after"][keep]
    inner = arrays["inner_before"][keep]
    inner_after = arrays["inner_after"][keep]
    adv_norm = arrays["adv_grad_norm"][keep]
    move = arrays["move_norm"][keep]
    lr = arrays["applied_lr"][keep]
    delta = phi_after - phi_before
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.where(move * adv_norm > 0, -inner / (move * adv_norm), 0.0)
        secant_curvature = np.where(move > 0, (inner_after - inner) / move**2, 0.0)

    row = dict(
        run_id=meta["run_id"],
        git_commit=meta.get("git_commit"),
        git_dirty=meta.get("git_dirty"),
        condition=meta["condition"],
        poisonkey=meta["poisonkey"],
        run_index=meta["run_index"],
        steps=int(keep.sum()),
        target_acc=meta["summary"].get("target_acc"),
        target_loss=meta["summary"].get("target_loss"),
        target_margin=meta["summary"].get("target_margin"),
        valid_acc=meta["summary"].get("valid_acc"),
        lr_sum=lr.sum(),
        lr_squared_sum=np.square(lr).sum(),
    )
    total = max(len(kinds), 1)
    for code, name in NAMES.items():
        row[f"fraction_{name}"] = float((kinds == code).sum() / total)
        row[f"loss_change_{name}"] = float(delta[kinds == code].sum())

    descent = inner < 0
    wolfe = kinds == W
    small = (kinds == S1) | (kinds == S2)
    ascent = (kinds == UP) | (kinds == UDOWN)
    row["fraction_descent"] = float(descent.sum() / total)
    row["wolfe_given_descent"] = float(wolfe.sum() / descent.sum()) if descent.any() else float("nan")
    searched = np.isfinite(arrays["search_satisfied"][keep])
    accepted = searched & (arrays["search_satisfied"][keep] > 0)
    row["search_accept_rate"] = float(accepted.sum() / searched.sum()) if searched.any() else float("nan")
    row["applied_wolfe_given_accept"] = (
        float((wolfe & accepted).sum() / accepted.sum()) if accepted.any() else float("nan")
    )
    row["sum_cos2_wolfe"] = float(np.square(cosine[wolfe]).sum())
    row["sum_cos_move_small"] = float((cosine[small] * move[small]).sum())
    row["sum_move2_overshoot"] = float(np.square(move[kinds == O]).sum())
    row["min_adv_norm_wolfe"] = float(adv_norm[wolfe].min()) if wolfe.any() else float("nan")
    row["min_adv_norm_small"] = float(adv_norm[small].min()) if small.any() else float("nan")

    # BatchNorm buffers change between steps, so the steps do not telescope exactly.
    row["loss_change_total"] = float(phi_after[-1] - phi_before[0]) if len(kinds) else float("nan")
    row["loss_change_steps"] = float(delta.sum())
    row["loss_change_between_steps"] = float((phi_before[1:] - phi_after[:-1]).sum())

    # Cancellation: rises on ascent steps against falls on sufficiently descending steps.
    sufficient = descent & (delta <= (1 - eta) * inner)
    rises = float(inner[ascent].sum())
    falls = float(-inner[sufficient].sum())
    row["sum_inner_ascent"] = rises
    row["sum_inner_sufficient_descent"] = falls
    row["rise_to_fall_ratio"] = rises / falls if falls > 0 else float("nan")
    row["sum_move2_not_sufficient"] = float(np.square(move[~sufficient]).sum())

    # Last-Wolfe bound with the largest secant curvature seen as an estimate of ell.
    row["max_secant_curvature"] = float(np.abs(secant_curvature).max()) if len(kinds) else float("nan")
    row["final_adv_norm"] = float(arrays["adv_grad_norm_after"][keep][-1]) if len(kinds) else float("nan")
    positions = np.flatnonzero(wolfe)
    if positions.size and row["max_secant_curvature"] > 0:
        last = int(positions[-1])
        ell = row["max_secant_curvature"]
        row["steps_since_last_wolfe"] = len(kinds) - 1 - last
        row["move_since_last_wolfe"] = float(move[last:].sum())
        row["last_wolfe_cos"] = float(cosine[last])
        row["last_wolfe_bound"] = float(
            ell * move[last] / ((1 - meta["c2"]) * cosine[last]) + ell * move[last:].sum()
        )
    else:
        row.update(
            steps_since_last_wolfe=float("nan"),
            move_since_last_wolfe=float("nan"),
            last_wolfe_cos=float("nan"),
            last_wolfe_bound=float("nan"),
        )
    return row


def full_gradient_rows(meta):
    for record in meta.get("full_gradients", []):
        yield dict(
            condition=meta["condition"],
            poisonkey=meta["poisonkey"],
            run_index=meta["run_index"],
            run_id=meta["run_id"],
            **record,
        )


def parse_filters(items):
    return dict(item.split("=", 1) for item in items or [])


def _same_value(value, expected):
    if isinstance(value, list):
        value = ",".join(str(item) for item in value)
    try:
        return float(value) == float(expected)
    except (TypeError, ValueError):
        return str(value) == expected


def matches_filters(meta, filters):
    """Match run-level keys such as vseed first, then the settings; 16 equals 16.0."""
    for key, expected in filters.items():
        value = meta[key] if key in meta else meta["config"].get(key)
        if not _same_value(value, expected):
            return False
    return True


def load_runs(root, from_epoch=0, eta=0.1, filters=None, conditions=None):
    """Summarize stored runs, refusing to mix several experiments into one condition."""
    store = RunStore(root)
    rows, full_rows = [], []
    seen = {}
    for meta in store.iter_metas():
        if not matches_filters(meta, filters or {}):
            continue
        if conditions is not None and meta["condition"] not in conditions:
            continue
        key = (meta["condition"], str(meta["poisonkey"]), meta["run_index"])
        if key in seen:
            raise ValueError(
                f"Runs {seen[key]} and {meta['run_id']} are both {key}. "
                "Narrow them down with --filter, e.g. --filter run_revision=..."
            )
        seen[key] = meta["run_id"]
        with np.load(store.run_dir(meta["run_id"]) / "steps.npz") as arrays:
            rows.append(summarize_run(arrays, meta, from_epoch, eta))
        full_rows.extend(full_gradient_rows(meta))
    return rows, full_rows


def pair_means(rows, metric):
    """Map condition -> poison key -> mean of the metric over that poison's runs."""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        value = row.get(metric)
        if value is not None and np.isfinite(float(value)):
            grouped[row["condition"]][str(row["poisonkey"])].append(float(value))
    return {
        condition: {key: float(np.mean(values)) for key, values in pairs.items()}
        for condition, pairs in grouped.items()
    }


def bootstrap_interval(values, resamples=100_000, seed=0):
    values = np.asarray(values, dtype=float)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(resamples, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(float(item) for item in np.quantile(means, [0.025, 0.975]))


def sign_flip_p_value(differences, resamples=100_000, seed=0):
    """Two-sided sign-flip test of paired differences; exact up to 16 nonzero pairs."""
    differences = np.asarray(differences, dtype=float)
    differences = differences[differences != 0]
    if differences.size == 0:
        return 1.0
    observed = abs(differences.sum())
    if differences.size <= 16:
        signs = np.array(list(itertools.product([1, -1], repeat=differences.size)))
    else:
        generator = np.random.default_rng(seed)
        signs = generator.choice([1, -1], size=(resamples, differences.size))
    return float((np.abs((signs * differences).sum(axis=1)) >= observed - 1e-12).mean())


def condition_rows(rows, metrics):
    output = []
    for metric in metrics:
        for condition, pairs in sorted(pair_means(rows, metric).items()):
            values = list(pairs.values())
            low, high = bootstrap_interval(values)
            output.append(
                dict(
                    metric=metric,
                    condition=condition,
                    pairs=len(values),
                    mean=float(np.mean(values)),
                    std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    ci95_low=low,
                    ci95_high=high,
                )
            )
    return output


def comparison_rows(rows, metrics):
    output = []
    for metric in metrics:
        means = pair_means(rows, metric)
        for left, right in itertools.combinations(sorted(means), 2):
            shared = sorted(set(means[left]) & set(means[right]))
            if not shared:
                continue
            differences = [means[left][key] - means[right][key] for key in shared]
            low, high = bootstrap_interval(differences)
            output.append(
                dict(
                    metric=metric,
                    left=left,
                    right=right,
                    pairs=len(shared),
                    nonzero_pairs=int(np.count_nonzero(differences)),
                    mean_difference=float(np.mean(differences)),
                    ci95_low=low,
                    ci95_high=high,
                    sign_flip_p=sign_flip_p_value(differences),
                )
            )
    return output


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", help="The --data_root of the runs.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--filter",
        action="append",
        help="Keep runs whose setting matches, e.g. --filter budget=0.01. Repeatable.",
    )
    parser.add_argument("--from-epoch", type=int, default=0)
    parser.add_argument("--eta", type=float, default=0.1)
    parser.add_argument(
        "--metrics",
        default=(
            "target_acc,target_margin,target_loss,valid_acc,fraction_descent,fraction_W,"
            "wolfe_given_descent,sum_cos2_wolfe,rise_to_fall_ratio,move_since_last_wolfe,final_adv_norm"
        ),
    )
    args = parser.parse_args()
    rows, full_rows = load_runs(args.data_root, args.from_epoch, args.eta, parse_filters(args.filter))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = args.metrics.split(",")
    write_csv(output_dir / "runs.csv", rows)
    write_csv(output_dir / "conditions.csv", condition_rows(rows, metrics))
    write_csv(output_dir / "comparisons.csv", comparison_rows(rows, metrics))
    write_csv(output_dir / "full_gradients.csv", full_rows)


if __name__ == "__main__":
    main()
