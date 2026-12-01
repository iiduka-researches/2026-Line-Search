"""Generate shell commands for the reviewer-response experiment matrix."""

import argparse
import shlex
from pathlib import Path


LR_POLICIES = [
    ("step", ["--scheduler", "linear", "--lr", "0.1"]),
    ("fixed-0.1", ["--scheduler", "none", "--lr", "0.1"]),
    ("fixed-0.01", ["--scheduler", "none", "--lr", "0.01"]),
    ("fixed-0.001", ["--scheduler", "none", "--lr", "0.001"]),
    ("cosine", ["--scheduler", "cosine", "--lr", "0.1"]),
    ("wolfe", ["--scheduler", "linear", "--lr", "0.1", "--wolfe", "0.9", "1e-4"]),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Write a shell script for the minimal LR ablation reviewer experiments."
    )
    parser.add_argument(
        "--output",
        default="my_experiment/reviewer_lr_ablation.sh",
        help="Shell script to write.",
    )
    parser.add_argument(
        "--runner",
        default="uv run python",
        help='Command prefix, e.g. "uv run python" or "python".',
    )
    parser.add_argument("--poisonkeys", default="0-9", help="Comma list and/or ranges.")
    parser.add_argument("--net", default="ResNet18")
    parser.add_argument("--dataset", default="CIFAR10")
    parser.add_argument("--budget", default="0.01")
    parser.add_argument("--epochs", default="40")
    parser.add_argument("--vruns", default="8")
    parser.add_argument("--linesearch-epoch", default="15")
    parser.add_argument("--pretrained-model", default="ResNet18_CIFAR10")
    parser.add_argument(
        "--stats-path",
        default="reviewer_stats/raw_stats.jsonl",
        help="JSONL file for per-epoch trajectories.",
    )
    parser.add_argument(
        "--skip-track-alignment",
        action="store_true",
        help="Do not add --track_alignment to generated commands.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to the output file instead of replacing it.",
    )
    return parser.parse_args()


def expand_keys(spec):
    keys = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            keys.extend(range(int(start), int(end) + 1))
        else:
            keys.append(int(part))
    return keys


def quote_parts(parts):
    return " ".join(shlex.quote(str(part)) for part in parts if str(part) != "")


def command(args, policy_name, policy_args, poisonkey):
    parts = shlex.split(args.runner) + [
        "brew_poison.py",
        "--name",
        f"reviewer_lr_{policy_name}",
        "--net",
        args.net,
        "--dataset",
        args.dataset,
        "--recipe",
        "gradient-matching",
        "--budget",
        args.budget,
        "--poisonkey",
        str(poisonkey),
        "--pmix",
        "--epochs",
        args.epochs,
        "--vruns",
        args.vruns,
        "--load_pretrained_model",
        args.pretrained_model,
        "--stats_path",
        args.stats_path,
    ]
    if not args.skip_track_alignment:
        parts.append("--track_alignment")
    parts.extend(policy_args)
    if policy_name == "wolfe":
        parts.extend(["--linesearch_epoch", args.linesearch_epoch])
    return quote_parts(parts)


def main():
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    poisonkeys = expand_keys(args.poisonkeys)

    with output.open(mode) as handle:
        if not args.append:
            handle.write("#!/usr/bin/env bash\n")
            handle.write("set -euo pipefail\n\n")
        for policy_name, policy_args in LR_POLICIES:
            handle.write(f"# {policy_name}\n")
            for poisonkey in poisonkeys:
                handle.write(command(args, policy_name, policy_args, poisonkey))
                handle.write("\n")
            handle.write("\n")

    output.chmod(output.stat().st_mode | 0o111)
    print(f"Wrote {len(LR_POLICIES) * len(poisonkeys)} commands to {output}.")


if __name__ == "__main__":
    main()
