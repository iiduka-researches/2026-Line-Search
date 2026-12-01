"""Compare two learning-rate policies run by run under the same seeds.

For runs recorded with --diag_save_final_params, report the final parameter distance, the
first-order term sum_k |alpha_k - alpha'_k| ||g_k(theta'_k)|| of the perturbation bound, and
whether the attack outcome changed against the final margin.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forest.run_store import RunStore  # noqa: E402
from summarize_wolfe_diagnostics import matches_filters, parse_filters  # noqa: E402


def index_runs(store, condition, filters=None):
    runs = {}
    for meta in store.iter_metas():
        if meta["condition"] != condition or not matches_filters(meta, filters or {}):
            continue
        key = (str(meta["poisonkey"]), meta["run_index"])
        if key in runs:
            raise ValueError(f"Several runs match {condition} {key}. Narrow them down with --filter.")
        runs[key] = meta
    return runs


def compare_run(store, left_meta, right_meta):
    if left_meta["seeds"] != right_meta["seeds"]:
        raise ValueError(f"Seeds differ between {left_meta['run_id']} and {right_meta['run_id']}.")
    left_dir, right_dir = store.run_dir(left_meta["run_id"]), store.run_dir(right_meta["run_id"])
    with np.load(left_dir / "steps.npz") as left, np.load(right_dir / "steps.npz") as right:
        if len(left["applied_lr"]) != len(right["applied_lr"]):
            raise ValueError(f"Step counts differ between {left_dir} and {right_dir}.")
        first_order = np.nansum(
            np.abs(left["applied_lr"] - right["applied_lr"]) * right["train_grad_norm"]
        )
    distance = torch.linalg.vector_norm(
        torch.load(left_dir / "final_params.pt", weights_only=True)
        - torch.load(right_dir / "final_params.pt", weights_only=True)
    ).item()
    left_summary, right_summary = left_meta["summary"], right_meta["summary"]
    return dict(
        poisonkey=left_meta["poisonkey"],
        run_index=left_meta["run_index"],
        left_run_id=left_meta["run_id"],
        right_run_id=right_meta["run_id"],
        final_param_distance=distance,
        first_order_perturbation=float(first_order),
        margin_left=left_summary.get("target_margin"),
        margin_right=right_summary.get("target_margin"),
        target_acc_left=left_summary.get("target_acc"),
        target_acc_right=right_summary.get("target_acc"),
        outcome_changed=left_summary.get("target_acc") != right_summary.get("target_acc"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", help="The --data_root of the runs.")
    parser.add_argument("left", help="Condition name.")
    parser.add_argument("right", help="Condition name.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--filter", action="append", help="For example --filter budget=0.01.")
    args = parser.parse_args()
    store = RunStore(args.data_root)
    filters = parse_filters(args.filter)
    left_runs = index_runs(store, args.left, filters)
    right_runs = index_runs(store, args.right, filters)
    rows = [
        compare_run(store, left_runs[key], right_runs[key])
        for key in sorted(set(left_runs) & set(right_runs))
    ]
    if not rows:
        raise SystemExit("No matching runs were found.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}.")


if __name__ == "__main__":
    main()
