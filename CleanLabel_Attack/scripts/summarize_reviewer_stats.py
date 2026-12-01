"""Summarize poison experiment tables for reviewer-response statistics.

The training pipeline writes tab-separated ``table_*.csv`` files via
``forest.utils.record_results``. This script normalizes those rows into the
schema requested for rebuttal, reconstructs per-target success counts from
``target_acc_reinit`` and ``vruns``, and writes compact summary tables.
"""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build reviewer-response ASR, per-target, Tiny ImageNet, and cost tables."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Input table files or directories. Defaults to tables/ and CleanLabel_Attack/tables/.",
    )
    parser.add_argument(
        "--output-dir",
        default="reviewer_stats",
        help="Directory where summary CSV files are written.",
    )
    parser.add_argument(
        "--success-metric",
        default="target_acc_reinit",
        help="Column containing final target ASR for each table row.",
    )
    parser.add_argument(
        "--clean-acc-metric",
        default="val_acc_reinit",
        help="Column containing clean validation accuracy for each table row.",
    )
    return parser.parse_args()


def find_tables(inputs):
    if not inputs:
        inputs = ["tables", "CleanLabel_Attack/tables"]
    tables = []
    for raw_path in inputs:
        path = Path(raw_path)
        if path.is_file():
            tables.append(path)
        elif path.is_dir():
            tables.extend(sorted(path.rglob("table_*.csv")))
    return sorted({path.resolve() for path in tables})


def read_rows(tables):
    rows = []
    for table in tables:
        with table.open(newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row_idx, row in enumerate(reader):
                row["source_file"] = str(table)
                row["source_row"] = row_idx + 2
                rows.append(row)
    return rows


def first(row, *keys, default=""):
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return default


def to_float(value, default=None):
    if value in (None, ""):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(value, default=0):
    parsed = to_float(value)
    if parsed is None or math.isnan(parsed):
        return default
    return int(round(parsed))


def to_bool(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def parse_seconds(value):
    if value in (None, ""):
        return None
    parts = str(value).split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        if len(parts) == 2:
            minutes, seconds = parts
            return int(minutes) * 60 + float(seconds)
        return float(value)
    except ValueError:
        return None


def clean_label(value):
    text = str(value or "").strip()
    return re.sub(r"\s+", " ", text)


def base_method(row):
    recipe = first(row, "ARG_recipe", default=first(row, "recipe"))
    if recipe == "gradient-matching":
        method = "GM"
    else:
        method = recipe or "unknown"

    defense_type = clean_label(first(row, "ARG_defense_type"))
    friendly_noise = clean_label(first(row, "ARG_friendly_noise_type"))
    mixing_method = clean_label(first(row, "ARG_mixing_method"))
    if defense_type:
        if defense_type == "friendly":
            method += "+FRIENDS"
        else:
            method += f"+{defense_type}"
    if mixing_method:
        method += f"+{mixing_method}"
    if "bernoulli" in friendly_noise and "FRIENDS" in method:
        method += "(bernoulli)"
    return method


def lr_policy(row):
    wolfe = clean_label(first(row, "ARG_wolfe"))
    scheduler = clean_label(first(row, "ARG_scheduler", "scheduler")).lower()
    lr = clean_label(first(row, "ARG_lr", "lr"))

    if wolfe:
        return "corrected Wolfe"
    if scheduler == "cosine":
        return "cosine decay"
    if scheduler == "none":
        return f"fixed LR={lr}" if lr else "fixed LR"
    if scheduler == "cyclic":
        return "cyclic"
    return "step decay"


def target_pair_id(row):
    key = clean_label(first(row, "poisonkey", "ARG_poisonkey"))
    target = clean_label(first(row, "target"))
    adv_label = clean_label(first(row, "goal"))
    poison = clean_label(first(row, "poison"))
    if key:
        return key
    return f"{target}->{adv_label}|poison={poison}"


def normalize_rows(rows, success_metric, clean_acc_metric):
    normalized = []
    expanded = []
    for row in rows:
        dataset = clean_label(first(row, "ARG_dataset", default="unknown"))
        budget = clean_label(first(row, "budget", "ARG_budget", default=""))
        attempts = max(
            1,
            to_int(first(row, "vruns", "ARG_vruns"), default=1)
            * max(1, to_int(first(row, "ARG_targets"), default=1)),
        )
        asr = to_float(first(row, success_metric, "target_macc_reinit"), default=None)
        if asr is None:
            continue
        asr = max(0.0, min(1.0, asr))
        success_count = int(round(asr * attempts))
        success_count = max(0, min(attempts, success_count))
        clean_acc = to_float(first(row, clean_acc_metric, "val_acc_reinit"), default=None)

        record = dict(
            method=base_method(row),
            lr_policy=lr_policy(row),
            dataset=dataset,
            poison_budget=budget,
            target_pair_id=target_pair_id(row),
            source_file=row["source_file"],
            source_row=row["source_row"],
            row_id=f'{Path(row["source_file"]).name}:{row["source_row"]}',
            run_id=clean_label(first(row, "modelkey", "ARG_modelkey")),
            success_count=success_count,
            attempts=attempts,
            asr=success_count / attempts,
            clean_acc=clean_acc,
            target=clean_label(first(row, "target")),
            target_pred="",
            adv_label=clean_label(first(row, "goal")),
            poison_label=clean_label(first(row, "poison")),
            wolfe=clean_label(first(row, "ARG_wolfe")),
            scheduler=clean_label(first(row, "ARG_scheduler", "scheduler")),
            lr=clean_label(first(row, "ARG_lr", "lr")),
            defense=clean_label(first(row, "ARG_defense_type")),
            mixing=clean_label(first(row, "ARG_mixing_method")),
            train_time_sec=parse_seconds(first(row, "train_time")),
            brew_time_sec=parse_seconds(first(row, "brew_time")),
            test_time_sec=parse_seconds(first(row, "test_time")),
        )
        normalized.append(record)

        for run_idx in range(attempts):
            expanded.append(
                dict(
                    method=record["method"],
                    lr_policy=record["lr_policy"],
                    dataset=dataset,
                    poison_budget=budget,
                    target_pair_id=record["target_pair_id"],
                    run_id=run_idx,
                    success=1 if run_idx < success_count else 0,
                    clean_acc=clean_acc,
                    target_pred="",
                    adv_label=record["adv_label"],
                    source_row=record["row_id"],
                )
            )
    return normalized, expanded


def group_key(record):
    return (
        record["method"],
        record["lr_policy"],
        record["dataset"],
        record["poison_budget"],
    )


def summarize_pairs(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[group_key(record)].append(record)

    summary = []
    per_target = []
    for key, items in sorted(grouped.items()):
        method, policy, dataset, budget = key
        target_groups = defaultdict(list)
        for item in items:
            target_groups[item["target_pair_id"]].append(item)

        target_asrs = []
        clean_accs = []
        total_success = 0
        total_attempts = 0
        for target_id, target_items in sorted(target_groups.items()):
            successes = sum(item["success_count"] for item in target_items)
            attempts = sum(item["attempts"] for item in target_items)
            asr = successes / attempts if attempts else 0.0
            target_asrs.append(asr)
            target_clean = [
                item["clean_acc"] for item in target_items if item["clean_acc"] is not None
            ]
            if target_clean:
                clean_accs.append(mean(target_clean))
            total_success += successes
            total_attempts += attempts
            first_item = target_items[0]
            per_target.append(
                dict(
                    method=method,
                    lr_policy=policy,
                    dataset=dataset,
                    poison_budget=budget,
                    target_pair_id=target_id,
                    success=f"{successes}/{attempts}",
                    success_count=successes,
                    attempts=attempts,
                    asr=asr,
                    clean_acc_mean=mean(target_clean) if target_clean else "",
                    target=first_item["target"],
                    adv_label=first_item["adv_label"],
                    poison_label=first_item["poison_label"],
                    source_rows=len(target_items),
                )
            )

        summary.append(
            dict(
                method=method,
                lr_policy=policy,
                dataset=dataset,
                poison_budget=budget,
                n_target_pairs=len(target_groups),
                total_success=total_success,
                total_attempts=total_attempts,
                overall_asr=total_success / total_attempts if total_attempts else "",
                asr_mean_across_pairs=mean(target_asrs) if target_asrs else "",
                asr_std_across_pairs=stdev(target_asrs) if len(target_asrs) > 1 else 0.0,
                clean_acc_mean=mean(clean_accs) if clean_accs else "",
                clean_acc_std=stdev(clean_accs) if len(clean_accs) > 1 else 0.0,
            )
        )
    return summary, per_target


def summarize_cost(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[group_key(record)].append(record)

    rows = []
    for key, items in sorted(grouped.items()):
        method, policy, dataset, budget = key
        row = dict(
            method=method,
            lr_policy=policy,
            dataset=dataset,
            poison_budget=budget,
            n_rows=len(items),
        )
        for field in ["train_time_sec", "brew_time_sec", "test_time_sec"]:
            vals = [item[field] for item in items if item[field] is not None]
            row[f"{field}_mean"] = mean(vals) if vals else ""
            row[f"{field}_std"] = stdev(vals) if len(vals) > 1 else 0.0 if vals else ""
        totals = []
        for item in items:
            parts = [
                item[field]
                for field in ["train_time_sec", "brew_time_sec", "test_time_sec"]
                if item[field] is not None
            ]
            if parts:
                totals.append(sum(parts))
        row["total_time_sec_mean"] = mean(totals) if totals else ""
        row["total_time_sec_std"] = stdev(totals) if len(totals) > 1 else 0.0 if totals else ""
        rows.append(row)
    return rows


def tinyimagenet_protocol(per_target):
    tiny_rows = [row for row in per_target if row["dataset"] == "TinyImageNet"]
    totals = defaultdict(lambda: dict(success=0, attempts=0, n_pairs=0))
    for row in tiny_rows:
        key = (row["method"], row["lr_policy"], row["poison_budget"])
        totals[key]["success"] += row["success_count"]
        totals[key]["attempts"] += row["attempts"]
        totals[key]["n_pairs"] += 1

    protocol_rows = []
    for key, stats in sorted(totals.items()):
        method, policy, budget = key
        protocol_rows.append(
            dict(
                method=method,
                lr_policy=policy,
                dataset="TinyImageNet",
                poison_budget=budget,
                n_target_pairs=stats["n_pairs"],
                total_success=stats["success"],
                total_attempts=stats["attempts"],
                expected_denominator="10 pairs x 5 runs = 50",
                denominator_matches_50=stats["attempts"] == 50,
                overall_asr=stats["success"] / stats["attempts"]
                if stats["attempts"]
                else "",
            )
        )
    return protocol_rows


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    tables = find_tables(args.inputs)
    if not tables:
        raise SystemExit("No table_*.csv files found.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(tables)
    normalized, expanded = normalize_rows(
        rows,
        success_metric=args.success_metric,
        clean_acc_metric=args.clean_acc_metric,
    )
    summary, per_target = summarize_pairs(normalized)
    cost = summarize_cost(normalized)
    tiny = tinyimagenet_protocol(per_target)

    write_csv(output_dir / "normalized_rows.csv", normalized)
    write_csv(output_dir / "expanded_run_records.csv", expanded)
    write_csv(output_dir / "summary_by_method.csv", summary)
    write_csv(output_dir / "per_target_success.csv", per_target)
    write_csv(output_dir / "cost_summary.csv", cost)
    write_csv(output_dir / "tinyimagenet_protocol.csv", tiny)

    print(f"Read {len(rows)} rows from {len(tables)} table file(s).")
    print(f"Wrote reviewer summaries to {output_dir}.")


if __name__ == "__main__":
    main()
