"""Compute cumulative step sizes of the schedulers, with the training loop's stepping rules."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forest.victims.training import get_optimizers  # noqa: E402

PER_BATCH_SCHEDULERS = ("cyclic", "cosine", "cosine_warm", "linear")


def schedule_step_sizes(scheduler, lr, epochs, batch_size, train_size=50_000, dataset="CIFAR10"):
    """Return the scheduler's step size of every training step and the steps per epoch."""
    model = torch.nn.Linear(1, 1)
    defs = SimpleNamespace(
        optimizer="SGD", lr=lr, weight_decay=0.0, batch_size=batch_size, epochs=epochs, scheduler=scheduler
    )
    optimizer, lr_scheduler = get_optimizers(model, SimpleNamespace(dataset=dataset), defs)
    steps_per_epoch = int(np.ceil(train_size / batch_size))
    step_sizes = []
    for epoch in range(epochs):
        for batch in range(steps_per_epoch):
            step_sizes.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            is_final = epoch == epochs - 1 and batch == steps_per_epoch - 1
            if scheduler in PER_BATCH_SCHEDULERS and not is_final:
                lr_scheduler.step()
        if scheduler == "step":
            lr_scheduler.step()
    return np.asarray(step_sizes), steps_per_epoch


def describe(scheduler, lr, epochs, batch_size, train_size, from_epochs):
    step_sizes, steps_per_epoch = schedule_step_sizes(scheduler, lr, epochs, batch_size, train_size)
    row = dict(
        scheduler=scheduler,
        lr=lr,
        cumulative_lr_steps=step_sizes.sum(),
        cumulative_lr_epochs=step_sizes.sum() / steps_per_epoch,
        squared_lr_steps=np.square(step_sizes).sum(),
    )
    for epoch in from_epochs:
        row[f"share_from_epoch_{epoch}"] = step_sizes[epoch * steps_per_epoch :].sum() / step_sizes.sum()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedulers", default="cosine,linear,step,none")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-size", type=int, default=50_000)
    parser.add_argument("--from-epochs", default="14,27")
    parser.add_argument(
        "--target-mass-epochs",
        type=float,
        default=None,
        help="Print the initial lr that gives each scheduler this cumulative lr, in epochs.",
    )
    args = parser.parse_args()
    from_epochs = [int(item) for item in args.from_epochs.split(",")]
    for scheduler in args.schedulers.split(","):
        row = describe(scheduler, args.lr, args.epochs, args.batch_size, args.train_size, from_epochs)
        if args.target_mass_epochs is not None:
            matched_lr = args.lr * args.target_mass_epochs / row["cumulative_lr_epochs"]
            print(f"{scheduler} {matched_lr:.8g}")
        else:
            print({key: (round(value, 6) if isinstance(value, float) else value) for key, value in row.items()})


if __name__ == "__main__":
    main()
