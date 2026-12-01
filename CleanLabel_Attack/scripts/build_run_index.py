"""Rebuild the searchable SQLite index of a --data_root from its stored runs.

The run directories are the source of truth; the index can be deleted and rebuilt.

    sqlite3 data/index.sqlite "select condition, avg(target_acc) from runs group by condition"
"""

import argparse
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forest.run_store import RunStore  # noqa: E402
from summarize_wolfe_diagnostics import full_gradient_rows, summarize_run  # noqa: E402

SETTING_COLUMNS = (
    "net",
    "dataset",
    "recipe",
    "budget",
    "eps",
    "epochs",
    "batch_size",
    "lr",
    "scheduler",
    "optimizer",
    "wolfe",
    "linesearch_epoch",
    "lr_replay_mode",
    "lr_replay_run_offset",
    "run_revision",
)
META_COLUMNS = ("vseed", "poison_sha", "replay_source", "created", "git_commit", "git_dirty")


def to_sql_value(value):
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_row(store, meta):
    with np.load(store.run_dir(meta["run_id"]) / "steps.npz") as arrays:
        row = summarize_run(arrays, meta)
    config = meta["config"]
    for column in SETTING_COLUMNS:
        row[column] = config.get(column)
    for column in META_COLUMNS:
        row[column] = meta.get(column)
    return {key: to_sql_value(value) for key, value in row.items()}


def create_table(connection, name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    quoted = ", ".join(f'"{column}"' for column in columns)
    connection.execute(f"CREATE TABLE {name} ({quoted})")
    placeholders = ", ".join("?" for _ in columns)
    connection.executemany(
        f"INSERT INTO {name} ({quoted}) VALUES ({placeholders})",
        [[row.get(column) for column in columns] for row in rows],
    )


def build_index(root):
    store = RunStore(root)
    metas = list(store.iter_metas())
    runs = [run_row(store, meta) for meta in metas]
    full_gradients = [
        {key: to_sql_value(value) for key, value in row.items()}
        for meta in metas
        for row in full_gradient_rows(meta)
    ]
    handle, temporary = tempfile.mkstemp(dir=store.root, suffix=".sqlite")
    os.close(handle)
    connection = sqlite3.connect(temporary)
    try:
        if runs:
            create_table(connection, "runs", runs)
            connection.execute('CREATE UNIQUE INDEX runs_id ON runs ("run_id")')
            connection.execute('CREATE INDEX runs_condition ON runs ("condition", "poisonkey")')
        if full_gradients:
            create_table(connection, "full_gradients", full_gradients)
        connection.commit()
    finally:
        connection.close()
    path = store.root / "index.sqlite"
    os.replace(temporary, path)
    return path, len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root")
    path, count = build_index(parser.parse_args().data_root)
    print(f"Indexed {count} runs in {path}.")


if __name__ == "__main__":
    main()
