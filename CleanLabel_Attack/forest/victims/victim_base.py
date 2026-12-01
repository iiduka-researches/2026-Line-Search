"""Base victim class."""

from contextlib import contextmanager

import torch

from ..consts import BENCHMARK, SHARING_STRATEGY
from ..hyperparameters import training_strategy
from ..run_store import RunStore, compute_run_id, identifying_config
from ..utils import (
    average_dicts,
    derive_validation_run_seeds,
    save_torch_cache,
    set_random_seed,
    validate_cache_metadata,
)
from .diagnostics import STEP_TYPE_NAMES, LearningRateReplay, StepDiagnostics
from .models import get_model
from .training import get_optimizers, run_step

torch.backends.cudnn.benchmark = BENCHMARK
torch.multiprocessing.set_sharing_strategy(SHARING_STRATEGY)


FINETUNING_LR_DROP = 0.001
PRETRAIN_CHECKPOINT_FORMAT = "cleanlabel-pretrain-v1"


class _VictimBase:
    """Implement model-specific code and behavior.

    Expose:
    Attributes:
     - model
     - optimizer
     - scheduler
     - criterion

     Methods:
     - initialize
     - train
     - retrain
     - validate
     - iterate

     - compute
     - gradient
     - eval

     Internal methods that should ideally be reused by other backends:
     - _initialize_model
     - _step

    """

    def __init__(self, args, setup=dict(device=torch.device("cpu"), dtype=torch.float)):
        """Initialize empty victim."""
        self.args, self.setup = args, setup
        if self.args.ensemble < len(self.args.net):
            raise ValueError(
                f"More models requested than ensemble size."
                f"Increase ensemble size or reduce models."
            )
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.initialize(
            pretrain=True if self.args.pretrain_dataset is not None else False
        )

    def gradient(self, images, labels):
        """Compute the gradient of criterion(model) w.r.t to given data."""
        raise NotImplementedError()
        return grad, grad_norm

    def compute(self, function):
        """Compute function on all models.

        Function has arguments: model, ...
        """
        raise NotImplementedError()

    def distributed_control(self, inputs, labels, poison_slices, batch_positions):
        """Control distributed poison brewing, no-op in single network training."""
        randgen = None
        return inputs, labels, poison_slices, batch_positions, randgen

    def sync_gradients(self, input):
        """Sync gradients of given variable. No-op for single network training."""
        return input

    def reset_learning_rate(self):
        """Reset scheduler object to initial state."""
        raise NotImplementedError()

    def _refresh_training_components(self):
        """Rebuild defs, optimizer and scheduler for the current model(s)."""
        raise NotImplementedError()

    def _checkpoint_state(self):
        """Return backend-specific model state for checkpointing."""
        raise NotImplementedError()

    def _load_checkpoint_state(self, state):
        """Load backend-specific model state from a checkpoint."""
        raise NotImplementedError()

    def save_checkpoint(self, path, metadata, overwrite=False):
        """Save clean-trained model state for later poison brewing."""
        payload = dict(
            format=PRETRAIN_CHECKPOINT_FORMAT,
            model_state=self._checkpoint_state(),
            model_init_seed=self.model_init_seed,
            defs=self.defs.asdict() if hasattr(self.defs, "asdict") else self.defs,
            metadata=metadata,
        )
        save_torch_cache(path, payload, overwrite=overwrite)
        print(f"Pretrain checkpoint saved to {path}.")

    def _is_checkpoint_state(self, state):
        """Return whether a payload looks like torch model weights."""
        if isinstance(state, dict):
            return bool(state) and all(isinstance(key, str) for key in state) and all(
                torch.is_tensor(value) for value in state.values()
            )
        if isinstance(state, (list, tuple)):
            return bool(state) and all(self._is_checkpoint_state(item) for item in state)
        return False

    def _extract_legacy_checkpoint_state(self, payload):
        """Extract weights from older pretrain files without cache metadata."""
        if self._is_checkpoint_state(payload):
            return payload, "legacy raw state_dict"
        if isinstance(payload, dict):
            for key in ("model_state", "state_dict", "model_state_dict", "model", "net"):
                candidate = payload.get(key)
                if self._is_checkpoint_state(candidate):
                    return candidate, f"legacy {key} state_dict"
        return None, None

    def load_checkpoint(self, path, expected_metadata, strict=True):
        """Load clean-trained model state for poison brewing."""
        payload = torch.load(path, map_location=self.setup["device"], weights_only=False)
        if not isinstance(payload, dict) or payload.get("format") != PRETRAIN_CHECKPOINT_FORMAT:
            state, state_format = self._extract_legacy_checkpoint_state(payload)
            if state is None:
                raise ValueError(f"Invalid pretrain checkpoint format: {path}")
            if isinstance(payload, dict) and "model_init_seed" in payload:
                self.model_init_seed = payload["model_init_seed"]
            self._load_checkpoint_state(state)
            self._refresh_training_components()
            self.save_feature_representation()
            metadata_note = (
                "metadata not validated"
                if isinstance(payload, dict) and "metadata" in payload
                else "metadata not available"
            )
            print(
                f"Pretrain checkpoint loaded from {path} ({state_format}; {metadata_note})."
            )
            return {
                "format": {
                    "cached": state_format,
                    "expected": PRETRAIN_CHECKPOINT_FORMAT,
                }
            }
        for key in ("model_state", "model_init_seed", "metadata"):
            if key not in payload:
                raise ValueError(f"Pretrain checkpoint is missing key {key}: {path}")
        mismatches = validate_cache_metadata(
            payload["metadata"], expected_metadata, strict=strict
        )
        self.model_init_seed = payload["model_init_seed"]
        self._load_checkpoint_state(payload["model_state"])
        self._refresh_training_components()
        self.save_feature_representation()
        print(f"Pretrain checkpoint loaded from {path}.")
        return mismatches

    """ Methods to initialize and modify a model."""

    def initialize(self, seed=None):
        raise NotImplementedError()

    def reinitialize_last_layer(self, seed=None):
        raise NotImplementedError()

    def freeze_feature_extractor(self):
        raise NotImplementedError()

    def save_feature_representation(self):
        raise NotImplementedError()

    def load_feature_representation(self):
        raise NotImplementedError()

    @contextmanager
    def _temporary_training_config(self, epochs=None, scheduler=None):
        """Temporarily override training defs for a single train() call."""
        if epochs is None and scheduler is None:
            yield
            return

        original_epochs = self.args.epochs
        original_scheduler = self.args.scheduler
        try:
            if epochs is not None:
                self.args.epochs = epochs
            if scheduler is not None:
                self.args.scheduler = scheduler
            self._refresh_training_components()
            yield
        finally:
            self.args.epochs = original_epochs
            self.args.scheduler = original_scheduler
            self._refresh_training_components()

    @contextmanager
    def _temporary_epoch_budget(self, max_epoch=None):
        """Temporarily align scheduler construction with the active training loop length."""
        if max_epoch is None or max_epoch == self.defs.epochs:
            yield
            return

        with self._temporary_training_config(epochs=max_epoch):
            yield

    @contextmanager
    def _temporary_modelkey(self, modelkey=None):
        """Temporarily override the model initialization key."""
        if modelkey is None:
            yield
            return

        original_modelkey = self.args.modelkey
        try:
            self.args.modelkey = modelkey
            yield
        finally:
            self.args.modelkey = original_modelkey

    """ METHODS FOR (CLEAN) TRAINING AND TESTING OF BREWED POISONS"""

    def train(
        self,
        kettle,
        max_epoch=None,
        epochs_override=None,
        scheduler_override=None,
    ):
        """Clean (pre)-training of the chosen model, no poisoning involved."""
        print("Starting clean training ...")
        with self._temporary_training_config(
            epochs=epochs_override, scheduler=scheduler_override
        ):
            stats_clean = self._iterate(
                kettle,
                poison_delta=None,
                max_epoch=max_epoch,
                pretraining_phase=True if self.args.pretrain_dataset is not None else False,
            )

            if self.args.scenario in ["transfer", "finetuning"]:
                self.save_feature_representation()
                if self.args.scenario == "transfer":
                    self.freeze_feature_extractor()
                    self.eval()
                    print("Features frozen.")
                if self.args.pretrain_dataset is not None:
                    # Train a clean finetuned model/head
                    if self.args.scenario == "transfer":
                        self.reinitialize_last_layer(
                            reduce_lr_factor=1.0, seed=self.model_init_seed
                        )
                    else:
                        self.reinitialize_last_layer(
                            reduce_lr_factor=FINETUNING_LR_DROP,
                            seed=self.model_init_seed,
                            keep_last_layer=False,
                        )
                    # Finetune from base model
                    print(
                        f"Training clean {self.args.scenario} model on top of {self.args.pretrain_dataset} base model."
                    )
                    stats_clean = self._iterate(
                        kettle, poison_delta=None, max_epoch=max_epoch
                    )

        return stats_clean

    def retrain(self, kettle, poison_delta):
        """Check poison on the initialization it was brewed on."""
        if self.args.scenario == "from-scratch":
            self.initialize(seed=self.model_init_seed)
            print("Model re-initialized to initial seed.")
        elif self.args.scenario == "transfer":
            self.load_feature_representation()
            self.reinitialize_last_layer(
                reduce_lr_factor=1.0, seed=self.model_init_seed
            )
            print("Linear layer reinitialized to initial seed.")
        elif self.args.scenario == "finetuning":
            self.load_feature_representation()
            self.reinitialize_last_layer(
                reduce_lr_factor=FINETUNING_LR_DROP,
                seed=self.model_init_seed,
                keep_last_layer=False,
            )
            # print('Linear layer reinitialized to initial seed.')
            print("Completely warmstart finetuning!")
        return self._iterate(kettle, poison_delta=poison_delta)

    def _prepare_validation_model(self, seed):
        """Reset the model for one validation run, depending on the scenario."""
        if self.args.scenario == "from-scratch":
            self.initialize()
            print(f"Model reinitialized to seed {self.model_init_seed}.")
        elif self.args.scenario == "transfer":
            self.load_feature_representation()
            self.reinitialize_last_layer(reduce_lr_factor=1.0)
            print(f"Linear layer reinitialized to seed {self.model_init_seed}.")
        elif self.args.scenario == "finetuning":
            self.load_feature_representation()
            set_random_seed(seed)
            self.reinitialize_last_layer(
                reduce_lr_factor=FINETUNING_LR_DROP, keep_last_layer=True
            )
            print("Completely warmstart finetuning!")

    def _check_run_instruments(self):
        """Diagnostics and replay follow a single model through one training run."""
        if self.args.data_root is None and self.args.lr_replay_condition is None:
            return
        if self.args.ensemble > 1 or self.args.local_rank is not None:
            raise ValueError("--data_root and --lr_replay_condition need a single model on a single process.")
        if self.args.lr_replay_condition is not None:
            if self.args.data_root is None:
                raise ValueError("--lr_replay_condition reads its source from --data_root.")
            if self.args.wolfe:
                raise ValueError("--lr_replay_condition replaces the step sizes; do not combine it with --wolfe.")

    def _find_replay_source(self, store, config, poisonkey, run_index, poison_sha):
        if self.args.lr_replay_condition is None:
            return None
        return store.find_replay_source(
            config,
            self.args.lr_replay_condition,
            poisonkey,
            (run_index + self.args.lr_replay_run_offset) % self.args.vruns,
            self.args.validation_modelkey,
            poison_sha,
        )

    def validate(self, kettle, poison_delta):
        """Check poison on new initialization(s), one reproducible seed set per run.

        Every run is defined by (--vseed, poison key, run index). Results and seeds of
        the individual runs are kept in ``self.validation_runs``. With --data_root, runs
        are stored there, and a run that is already stored is loaded instead of repeated.
        """
        self._check_run_instruments()
        run_stats = list()
        self.validation_runs = list()
        poisonkey = getattr(kettle, "init_seed", self.args.poisonkey)
        store = RunStore(self.args.data_root) if self.args.data_root is not None else None
        config = identifying_config(self.args)
        poison_sha = store.register_poison(poison_delta, kettle) if store is not None else None

        for run_index in range(self.args.vruns):
            seeds = derive_validation_run_seeds(
                self.args.validation_modelkey, poisonkey, run_index
            )
            run_id, replay_source = None, None
            if store is not None:
                replay_source = self._find_replay_source(
                    store, config, poisonkey, run_index, poison_sha
                )
                run_id = compute_run_id(
                    config,
                    poisonkey,
                    run_index,
                    seeds,
                    poison_sha,
                    replay_source["run_id"] if replay_source is not None else None,
                )
                completed = store.load_completed(run_id)
                if completed is not None:
                    print(f"Validation run {run_index}: already stored as {run_id}, skipping.")
                    summary, stats = completed
                    run_stats.append(stats)
                    self.validation_runs.append(summary)
                    continue

            with self._temporary_modelkey(seeds["model"]):
                self._prepare_validation_model(seeds["model"])
            if hasattr(kettle, "set_run_seed"):
                kettle.set_run_seed(seeds["data"], seeds["augment"])
            set_random_seed(seeds["rest"])
            kettle.step_diagnostics = (
                StepDiagnostics(self.args, kettle, self.loss_fn) if store is not None else None
            )
            kettle.lr_replay = (
                LearningRateReplay.from_run_directory(
                    store.run_dir(replay_source["run_id"]),
                    self.args.lr_replay_mode,
                    seed=seeds["rest"],
                )
                if replay_source is not None
                else None
            )
            print(f"Validation run {run_index}: seeds {seeds}, id {run_id}")

            stats = self._iterate(kettle, poison_delta=poison_delta)
            run_stats.append(stats)
            summary = self._summarize_validation_run(run_index, seeds, stats, run_id)
            self.validation_runs.append(summary)
            if store is not None:
                diagnostics = kettle.step_diagnostics
                store.save_run(
                    run_id,
                    dict(
                        condition=self.args.name,
                        poisonkey=str(poisonkey),
                        run_index=run_index,
                        vseed=self.args.validation_modelkey,
                        seeds=seeds,
                        poison_sha=poison_sha,
                        replay_source=replay_source["run_id"] if replay_source is not None else None,
                        c1=diagnostics.c1,
                        c2=diagnostics.c2,
                        step_type_names=STEP_TYPE_NAMES,
                        summary=summary,
                        full_gradients=diagnostics.full_gradient_records,
                        mu_records=getattr(diagnostics, "mu_records", []),
                        config=config,
                    ),
                    stats,
                    diagnostics.step_arrays(),
                    diagnostics.final_parameters(),
                )
                kettle.step_diagnostics = None
        kettle.lr_replay = None
        return average_dicts(run_stats)

    @staticmethod
    def _summarize_validation_run(run_index, seeds, stats, run_id=None):
        """Keep one validation run's final results, which averaging would discard."""

        def last(key):
            values = stats.get(key)
            return values[-1] if values else None

        return dict(
            run_id=run_id,
            run_index=run_index,
            seeds=seeds,
            target_acc=last("target_accs"),
            target_loss=last("target_losses"),
            target_margin=last("target_margins"),
            valid_acc=last("valid_accs"),
            train_acc=last("train_accs"),
        )

    def eval(self, dropout=True):
        """Switch everything into evaluation mode."""
        raise NotImplementedError()

    def _iterate(self, kettle, poison_delta):
        """Validate a given poison by training the model and checking target accuracy."""
        raise NotImplementedError()

    def _adversarial_step(
        self, kettle, poison_delta, step, poison_targets, true_classes
    ):
        """Step through a model epoch to in turn minimize target loss."""
        raise NotImplementedError()

    def _initialize_model(self, model_name, pretrain=False):
        if pretrain and self.args.pretrain_dataset is not None:
            dataset = self.args.pretrain_dataset
        else:
            dataset = self.args.dataset

        model = get_model(model_name, dataset, pretrained=self.args.pretrained_model)
        model.frozen = False
        # Define training routine
        defs = training_strategy(model_name, self.args)
        optimizer, scheduler = get_optimizers(model, self.args, defs)

        return model, defs, optimizer, scheduler

    def _step(
        self,
        kettle,
        poison_delta,
        epoch,
        stats,
        model,
        defs,
        optimizer,
        scheduler,
        pretraining_phase=False,
    ):
        """Single epoch. Can't say I'm a fan of this interface, but ..."""
        run_step(
            kettle,
            poison_delta,
            epoch,
            stats,
            model,
            defs,
            optimizer,
            scheduler,
            loss_fn=self.loss_fn,
            pretraining_phase=pretraining_phase,
        )
