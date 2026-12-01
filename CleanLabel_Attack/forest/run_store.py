"""Content-addressed storage of validation runs.

Layout under --data_root:

    runs/{run_id}/meta.json          settings, seeds, code version, environment, results
    runs/{run_id}/stats.json         per-epoch statistics
    runs/{run_id}/steps.npz          per-step diagnostics
    runs/{run_id}/final_params.pt    optional
    poisons/{sha256}.pt              the poisons used

The run id is a hash of the settings, poison, seeds and run index, so a changed setting
creates a new run and an existing run is never overwritten. A run directory appears only
once it is complete, which is what makes interrupted experiments resumable.
"""

import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .utils import _json_ready

# Where files go, or what is identified separately, does not define a run.
NON_IDENTIFYING_ARGS = frozenset(
    {
        "benchmark",
        "cache_dataset",
        "cache_strict",
        "data_path",
        "data_root",
        "file",
        "lmdb_path",
        "load_poison",
        "load_pretrained_model",
        "local_rank",
        "lr_replay_condition",
        "modelsave_path",
        "only_brew",
        "overwrite_cache",
        "poison_path",
        "poisonkey",
        "pretrain_path",
        "save",
        "save_poison",
        "save_pretrained_model",
        "stats_path",
        "table_path",
        "validation_modelkey",
        "vruns",
    }
)

# A replayed sequence has to come from a run of the same experiment.
REPLAY_MATCH_KEYS = ("dataset", "net", "budget", "eps", "epochs", "batch_size")


# Arguments added after runs were stored. Left unset, they are omitted, so those runs keep their ids.
OMITTED_WHEN_UNSET = frozenset(
    {
        "step_milestones",
        "lr_min",
        "wolfe_fallback",
        "wolfe_fallback_rule",
        "wolfe_fallback_beta",
        "wolfe_fallback_power",
        "weight_decay",
        "wolfe_grow_factor",
        "wolfe_shrink_factor",
        "wolfe_max_alpha_factor",
        "wolfe_min_alpha_factor",
        "wolfe_geometric_bisection",
        "wolfe_rule",
        "wolfe_bounds",
        "wolfe_ratio_r",
        "armijo_delta",
        "goldstein_c",
        "wolfe_fallback_clip",
        "wolfe_band",
        "wolfe_adv_eval",
        "bn_freeze_epoch",
        "diag_mu_epochs",
        "diag_mu_batches",
        "diag_mu_rules",
    }
)


def identifying_config(args):
    return _json_ready(
        {
            key: value
            for key, value in vars(args).items()
            if key not in NON_IDENTIFYING_ARGS
            and not (key in OMITTED_WHEN_UNSET and value is None)
        }
    )


def compute_run_id(config, poisonkey, run_index, seeds, poison_sha, replay_source=None):
    payload = dict(
        config=config,
        poisonkey=str(poisonkey),
        run_index=run_index,
        seeds=seeds,
        poison_sha=poison_sha,
        replay_source=replay_source,
    )
    encoded = json.dumps(_json_ready(payload), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def poison_digest(poison_delta, poison_ids):
    digest = hashlib.sha256()
    digest.update(poison_delta.detach().cpu().numpy().tobytes())
    digest.update(torch.as_tensor(poison_ids).detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _git_output(*command):
    try:
        return subprocess.run(
            ["git", *command],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def code_version():
    """Commit of the running code, and whether tracked files differ from it.

    A container that mounts only this directory has no repository, so the host can pass
    both through RUN_GIT_COMMIT and RUN_GIT_DIRTY (the number of changed tracked files).
    """
    commit = os.environ.get("RUN_GIT_COMMIT")
    if commit:
        changed = os.environ.get("RUN_GIT_DIRTY")
        return dict(git_commit=commit, git_dirty=None if changed is None else changed.strip() != "0")
    status = _git_output("status", "--porcelain", "--untracked-files=no")
    return dict(
        git_commit=_git_output("rev-parse", "HEAD"),
        git_dirty=None if status is None else bool(status),
    )


def environment_description():
    return dict(
        hostname=platform.node(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        command_line=sys.argv,
    )


class RunStore:
    def __init__(self, root):
        self.root = Path(root)
        self.runs_dir = self.root / "runs"
        self.poisons_dir = self.root / "poisons"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.poisons_dir.mkdir(parents=True, exist_ok=True)

    def register_poison(self, poison_delta, kettle):
        """Keep a copy of the poison under its digest and return the digest."""
        if poison_delta is None:
            return None
        sha = poison_digest(poison_delta, kettle.poison_ids)
        path = self.poisons_dir / f"{sha}.pt"
        if not path.exists():
            payload = dict(
                poison_delta=poison_delta.detach().cpu(),
                poison_ids=torch.as_tensor(kettle.poison_ids).detach().cpu(),
                poison_setup=_json_ready(kettle.poison_setup),
                target_ids=_json_ready(getattr(kettle, "target_ids", None)),
            )
            with tempfile.NamedTemporaryFile(dir=self.poisons_dir, delete=False) as handle:
                torch.save(payload, handle)
            os.replace(handle.name, path)
        return sha

    def run_dir(self, run_id):
        return self.runs_dir / run_id

    def is_complete(self, run_id):
        return (self.run_dir(run_id) / "meta.json").is_file()

    def load_completed(self, run_id):
        """Return the stored summary and statistics of a finished run, or None."""
        if not self.is_complete(run_id):
            return None
        directory = self.run_dir(run_id)
        meta = json.loads((directory / "meta.json").read_text())
        stats = json.loads((directory / "stats.json").read_text())
        return meta["summary"], defaultdict(list, stats)

    def iter_metas(self):
        for path in sorted(self.runs_dir.glob("*/meta.json")):
            if not path.parent.name.startswith("."):  # unfinished runs
                yield json.loads(path.read_text())

    def find_replay_source(self, config, condition, poisonkey, run_index, seed_base, poison_sha):
        """Return the newest matching finished run of the given condition."""
        matches = [
            meta
            for meta in self.iter_metas()
            if meta["condition"] == condition
            and str(meta["poisonkey"]) == str(poisonkey)
            and meta["run_index"] == run_index
            and meta["vseed"] == seed_base
            and meta["poison_sha"] == poison_sha
            and all(meta["config"].get(key) == config.get(key) for key in REPLAY_MATCH_KEYS)
        ]
        if not matches:
            raise FileNotFoundError(
                f"No finished run of condition {condition!r} for poison key {poisonkey}, "
                f"run {run_index} in {self.root}."
            )
        return max(matches, key=lambda meta: meta["created"])

    def save_run(self, run_id, meta, stats, arrays, final_params=None):
        """Write all files of a run, then publish its directory in one step."""
        temporary = Path(tempfile.mkdtemp(prefix=f".{run_id}-", dir=self.runs_dir))
        try:
            np.savez_compressed(temporary / "steps.npz", **arrays)
            if final_params is not None:
                torch.save(final_params, temporary / "final_params.pt")
            (temporary / "stats.json").write_text(json.dumps(_json_ready(dict(stats)), sort_keys=True))
            meta = dict(
                meta,
                run_id=run_id,
                created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                **code_version(),
                environment=environment_description(),
            )
            (temporary / "meta.json").write_text(json.dumps(_json_ready(meta), indent=1, sort_keys=True))
            try:
                os.replace(temporary, self.run_dir(run_id))
            except OSError:
                if not self.is_complete(run_id):
                    raise
                shutil.rmtree(temporary)  # Another process finished the same run first.
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
