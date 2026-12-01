"""Export reviewer stats JSON/JSONL into a flat trajectory CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from reviewer_stats_utils import (
    TRAJECTORY_FIELDS,
    config_key,
    dedupe_runs,
    load_runs,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Flatten reviewer stats JSON/JSONL outputs into epoch trajectories."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Stats files or directories. Defaults to reviewer_stats/raw_stats.jsonl.",
    )
    parser.add_argument(
        "--output",
        default="reviewer_stats/epoch_trajectories.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--dedupe",
        choices=["none", "latest-config"],
        default="none",
        help="Keep every payload or only the latest row per config+poisonkey.",
    )
    return parser.parse_args()


def rows_from_run(run: dict):
    stats = run["stats"]
    max_len = max(
        [len(stats[field]) for field in TRAJECTORY_FIELDS if isinstance(stats.get(field), list)]
        or [0]
    )
    args = run["args"]
    for epoch in range(max_len):
        row = dict(
            source_file=run["source_file"],
            source_index=run["source_index"],
            created=run["created"],
            experiment_name=run["name"],
            policy_family=run["policy_family"],
            policy_label=run["policy_label"],
            dataset=run["dataset"],
            net=run["net"],
            poisonkey=run["poisonkey"],
            target=run["target"],
            adv_label=run["adv_label"],
            poison_label=run["poison_label"],
            modelkey=run["modelkey"],
            scheduler=args.get("scheduler", ""),
            lr=args.get("lr", ""),
            linesearch_epoch=args.get("linesearch_epoch", ""),
            wolfe_enabled=1 if run["wolfe"] else 0,
            wolfe_params=" ".join(str(item) for item in (args.get("wolfe") or [])),
            epoch=epoch,
        )
        for field in TRAJECTORY_FIELDS:
            values = stats.get(field)
            row[field] = values[epoch] if isinstance(values, list) and epoch < len(values) else ""
        yield row


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_file",
        "source_index",
        "created",
        "experiment_name",
        "policy_family",
        "policy_label",
        "dataset",
        "net",
        "poisonkey",
        "target",
        "adv_label",
        "poison_label",
        "modelkey",
        "scheduler",
        "lr",
        "linesearch_epoch",
        "wolfe_enabled",
        "wolfe_params",
        "epoch",
    ] + TRAJECTORY_FIELDS
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    runs, stats_files = load_runs(args.inputs)
    if args.dedupe == "latest-config":
        runs = dedupe_runs(runs, key_fn=config_key)

    rows = []
    for run in runs:
        rows.extend(rows_from_run(run))
    output_path = Path(args.output)
    try:
        write_csv(output_path, rows)
    except PermissionError as exc:
        raise SystemExit(
            "Could not write output CSV because the target path is not writable: "
            f"{output_path}. Try a different path such as "
            f"{output_path.with_name(output_path.stem + '.generated' + output_path.suffix)}"
        ) from exc
    print(
        f"Wrote {len(rows)} trajectory rows from {len(runs)} run(s) "
        f"loaded out of {len(stats_files)} stats file(s)."
    )


if __name__ == "__main__":
    main()
