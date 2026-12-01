"""Single model default victim class."""

import copy
from collections import defaultdict

import numpy as np
import torch

from ..consts import BENCHMARK
from ..hyperparameters import training_strategy
from ..utils import set_random_seed
from .models import get_model
from .training import get_optimizers

torch.backends.cudnn.benchmark = BENCHMARK

from .victim_base import _VictimBase


class _VictimSingle(_VictimBase):
    """Implement model-specific code and behavior for a single model on a single GPU.

    This is the simplest victim implementation.

    """

    """ Methods to initialize a model."""

    def initialize(self, pretrain=False, seed=None):
        if self.args.modelkey is None:
            if seed is None:
                self.model_init_seed = np.random.randint(0, 2**32 - 1)
            else:
                self.model_init_seed = seed
        else:
            self.model_init_seed = self.args.modelkey
        set_random_seed(self.model_init_seed)
        self.model, self.defs, self.optimizer, self.scheduler = self._initialize_model(
            self.args.net[0], pretrain=pretrain
        )

        self.model.to(**self.setup)
        if torch.cuda.device_count() > 1:
            self.model = torch.nn.DataParallel(self.model)
            self.model.frozen = self.model.module.frozen
        print(
            f"{self.args.net[0]} model initialized with random key {self.model_init_seed}."
        )
        print(repr(self.defs))

    def reinitialize_last_layer(
        self, reduce_lr_factor=1.0, seed=None, keep_last_layer=False
    ):
        if not keep_last_layer:
            if self.args.modelkey is None:
                if seed is None:
                    self.model_init_seed = np.random.randint(0, 2**32 - 1)
                else:
                    self.model_init_seed = seed
            else:
                self.model_init_seed = self.args.modelkey
            set_random_seed(self.model_init_seed)

            # We construct a full replacement model, so that the seed matches up with the initial seed,
            # even if all of the model except for the last layer will be immediately discarded.
            replacement_model = get_model(
                self.args.net[0],
                self.args.dataset,
                pretrained=self.args.pretrained_model,
            )

            # Rebuild model with new last layer
            frozen = self.model.frozen
            self.model = torch.nn.Sequential(
                *list(self.model.children())[:-1],
                torch.nn.Flatten(),
                list(replacement_model.children())[-1],
            )
            self.model.frozen = frozen
            self.model.to(**self.setup)
            if torch.cuda.device_count() > 1:
                self.model = torch.nn.DataParallel(self.model)
                self.model.frozen = self.model.module.frozen

        # Define training routine
        # Reinitialize optimizers here
        self.defs = training_strategy(self.args.net[0], self.args)
        self.defs.lr *= reduce_lr_factor
        self.optimizer, self.scheduler = get_optimizers(
            self.model, self.args, self.defs
        )
        print(
            f"{self.args.net[0]} last layer re-initialized with random key {self.model_init_seed}."
        )
        print(repr(self.defs))

    def freeze_feature_extractor(self):
        """Freezes all parameters and then unfreeze the last layer."""
        self.model.frozen = True
        for param in self.model.parameters():
            param.requires_grad = False

        for param in list(self.model.children())[-1].parameters():
            param.requires_grad = True

    def save_feature_representation(self):
        self.clean_model = copy.deepcopy(self.model)

    def load_feature_representation(self):
        self.model = copy.deepcopy(self.clean_model)

    def _checkpoint_model(self):
        return self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model

    def _checkpoint_state(self):
        return self._checkpoint_model().state_dict()

    def _load_checkpoint_state(self, state):
        checkpoint_model = self._checkpoint_model()
        try:
            checkpoint_model.load_state_dict(state)
        except RuntimeError:
            if isinstance(state, dict) and all(
                isinstance(key, str) and key.startswith("module.") for key in state
            ):
                checkpoint_model.load_state_dict(
                    {key.removeprefix("module."): value for key, value in state.items()}
                )
            else:
                raise
        self.model.to(**self.setup)

    """ METHODS FOR (CLEAN) TRAINING AND TESTING OF BREWED POISONS"""

    def _iterate(self, kettle, poison_delta, max_epoch=None, pretraining_phase=False):
        """Validate a given poison by training the model and checking target accuracy."""
        with self._temporary_epoch_budget(max_epoch):
            stats = defaultdict(list)

            if max_epoch is None:
                max_epoch = self.defs.epochs

            single_setup = (self.model, self.defs, self.optimizer, self.scheduler)
            for self.epoch in range(max_epoch):
                self._step(
                    kettle,
                    poison_delta,
                    self.epoch,
                    stats,
                    *single_setup,
                    pretraining_phase,
                )
                if self.args.dryrun:
                    break
        return stats

    def step(self, kettle, poison_delta, poison_targets, true_classes):
        """Step through a model epoch. Optionally: minimize target loss."""
        stats = defaultdict(list)

        single_setup = (self.model, self.defs, self.optimizer, self.scheduler)
        self._step(kettle, poison_delta, self.epoch, stats, *single_setup)
        self.epoch += 1
        if self.epoch > self.defs.epochs:
            self.epoch = 0
            print("Model reset to epoch 0.")
            self.model, self.defs, self.optimizer, self.scheduler = (
                self._initialize_model(self.args.net[0])
            )
            self.model.to(**self.setup)
            if (
                torch.cuda.device_count() > 1
                and "meta" not in self.defs.novel_defense["type"]
            ):
                self.model = torch.nn.DataParallel(self.model)
                self.model.frozen = self.model.module.frozen
        return stats

    """ Various Utilities."""

    def eval(self, dropout=False):
        """Switch everything into evaluation mode."""

        def apply_dropout(m):
            """https://discuss.pytorch.org/t/dropout-at-test-time-in-densenet/6738/6."""
            if type(m) == torch.nn.Dropout:
                m.train()

        self.model.eval()
        if dropout:
            self.model.apply(apply_dropout)

    def _refresh_training_components(self):
        """Refresh defs, optimizer and scheduler while keeping model weights."""
        self.defs = training_strategy(self.args.net[0], self.args)
        self.optimizer, self.scheduler = get_optimizers(self.model, self.args, self.defs)

    def reset_learning_rate(self):
        """Reset scheduler object to initial state."""
        self._refresh_training_components()

    def gradient(self, images, labels, criterion=None):
        """Compute the gradient of criterion(model) w.r.t to given data."""
        if criterion is None:
            loss = self.loss_fn(self.model(images), labels)
        else:
            loss = criterion(self.model(images), labels)
        differentiable_params = [p for p in self.model.parameters() if p.requires_grad]
        gradients = torch.autograd.grad(loss, differentiable_params, only_inputs=True)
        grad_norm = 0
        for grad in gradients:
            grad_norm += grad.detach().pow(2).sum()
        grad_norm = grad_norm.sqrt()
        return gradients, grad_norm

    def worst_sharp_grad(self, images, labels, criterion=None, sigma=0.05):
        """Sharpness-aware (worst-case) gradient used by the SAPA objective.

        Ascend to the worst point inside a sigma-ball around the current weights
        (SAM-style adversarial weight perturbation), then return the gradient there.
        """
        import copy

        if criterion is None:
            criterion = self.loss_fn
        differentiable_params = [p for p in self.model.parameters() if p.requires_grad]

        # Gradient at the current weights.
        loss = criterion(self.model(images), labels)
        grad_ = torch.autograd.grad(loss, differentiable_params, only_inputs=True)

        grad_norm = 0
        for grad in grad_:
            grad_norm += grad.detach().pow(2).sum()
        grad_norm = grad_norm.sqrt()
        scale = sigma / (grad_norm + 1e-12)

        # Ascend to the worst-case point inside the sigma-ball.
        net_clone = copy.deepcopy(self.model)
        clone_params = [p for p in net_clone.parameters() if p.requires_grad]
        with torch.no_grad():
            for p, g in zip(clone_params, grad_):
                p.add_(g * scale.to(p))

        # Gradient at the perturbed (worst-case) weights.
        loss = criterion(net_clone(images), labels)
        gradients = torch.autograd.grad(loss, clone_params, only_inputs=True)

        grad_norm = 0
        for grad in gradients:
            grad_norm += grad.detach().pow(2).sum()
        grad_norm = grad_norm.sqrt()
        return gradients, grad_norm

    def compute(self, function, *args):
        r"""Compute function on the given optimization problem, defined by criterion \circ model.

        Function has arguments: model, criterion
        """
        return function(self.model, self.optimizer, *args)
