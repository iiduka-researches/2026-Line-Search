"""Implement an ArgParser common to both brew_poison.py and dist_brew_poison.py ."""

import argparse


def options():
    """Construct the central argument parser, filled with useful defaults.

    The first block is essential to test poisoning in different scenarios.
    The options following afterwards change the algorithm in various ways and are set to reasonable defaults.
    """
    parser = argparse.ArgumentParser(
        description="Construct poisoned training data for the given network and dataset"
    )

    ###########################################################################
    # Central:
    parser.add_argument(
        "--net", default="ResNet18", type=lambda s: [str(item) for item in s.split(",")]
    )
    parser.add_argument(
        "--dataset",
        default="CIFAR10",
        type=str,
        choices=[
            "CIFAR10",
            "CIFAR100",
            "ImageNet",
            "ImageNet1k",
            "MNIST",
            "TinyImageNet",
        ],
    )
    parser.add_argument(
        "--recipe",
        default="gradient-matching",
        type=str,
        choices=[
            "gradient-matching",
            "gradient-matching-private",
            "gradient-matching-mt",
            "watermark",
            "poison-frogs",
            "metapoison",
            "hidden-trigger",
            "metapoison-v2",
            "metapoison-v3",
            "bullseye",
            "patch",
            "gradient-matching-hidden",
            "convex-polytope",
        ],
    )
    parser.add_argument(
        "--threatmodel",
        default="single-class",
        type=str,
        choices=["single-class", "third-party", "random-subset"],
    )
    parser.add_argument(
        "--scenario",
        default="from-scratch",
        type=str,
        choices=["from-scratch", "transfer", "finetuning"],
    )

    # Reproducibility management:
    parser.add_argument(
        "--poisonkey",
        default=None,
        type=str,
        help="Initialize poison setup with this key.",
    )  # Also takes a triplet 0-3-1
    parser.add_argument(
        "--modelkey", default=None, type=int, help="Initialize the model with this key."
    )
    parser.add_argument(
        "--vseed",
        "--vmodelkey",
        "--validation_modelkey",
        dest="validation_modelkey",
        default=0,
        type=int,
        help=(
            "Base seed of the validation runs. Each of the --vruns runs derives its model, "
            "minibatch and augmentation seeds from this value, the poison key and the run "
            "index, independently of the learning-rate policy. "
            "This does not change poison/pretrain cache compatibility."
        ),
    )
    parser.add_argument(
        "--deterministic", action="store_true", help="Disable CUDNN non-determinism."
    )

    # Poison properties / controlling the strength of the attack:
    parser.add_argument(
        "--eps",
        default=16,
        type=float,
        help='Epsilon bound of the attack in a ||.||_p norm. p=Inf for all recipes except for "patch".',
    )
    parser.add_argument(
        "--budget",
        default=0.01,
        type=float,
        help="Fraction of training data that is poisoned",
    )
    parser.add_argument("--targets", default=1, type=int, help="Number of targets")
    parser.add_argument(
        "--patch_size",
        default=8,
        type=int,
        help="Size of patch to be added to test data (htbd attack)",
    )
    # Files and folders
    parser.add_argument(
        "--name",
        default="",
        type=str,
        help="Name tag for the result table and possibly for export folders.",
    )
    parser.add_argument("--table_path", default="tables/", type=str)
    parser.add_argument("--poison_path", default="poisons/", type=str)
    parser.add_argument(
        "--pretrain_path",
        default=None,
        type=str,
        help="Path to a clean-training checkpoint cache. Loads it if present, otherwise saves after clean training.",
    )
    parser.add_argument(
        "--overwrite_cache",
        action="store_true",
        help="Allow overwriting pretrain/poison cache files.",
    )
    parser.add_argument(
        "--cache_strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail when cache metadata does not match the current run.",
    )
    parser.add_argument("--data_path", default="./dataset/", type=str)
    parser.add_argument("--modelsave_path", default="./models/", type=str)
    ###########################################################################

    # Mixing defense
    parser.add_argument(
        "--mixing_method",
        default=None,
        type=str,
        help="Which mixing data augmentation to use.",
    )
    parser.add_argument(
        "--mixing_disable_correction",
        action="store_false",
        help="Disable correcting the loss term appropriately after data mixing.",
    )
    parser.add_argument(
        "--mixing_strength", default=1.0, type=float, help="How strong is the mixing."
    )

    parser.add_argument(
        "--disable_adaptive_attack",
        action="store_false",
        help="Do not use a defended model as input for poisoning. [Defend only in poison validation]",
    )
    parser.add_argument(
        "--defend_features_only",
        action="store_true",
        help="Only defend during the initial pretraining before poisoning. [Defend only in pretraining]",
    )
    # Note: If --disable_adaptive_attack and --defend_features_only, then the defense is never activated

    # Privacy defenses
    parser.add_argument(
        "--gradient_noise",
        default=None,
        type=float,
        help="Add custom gradient noise during training.",
    )
    parser.add_argument(
        "--gradient_clip",
        default=None,
        type=float,
        help="Add custom gradient clip during training.",
    )

    # Adversarial defenses
    parser.add_argument(
        "--defense_type", default=None, type=str, help="Add custom novel defenses."
    )
    parser.add_argument(
        "--defense_strength",
        default=None,
        type=float,
        help="Add custom strength to novel defenses.",
    )
    parser.add_argument(
        "--defense_steps",
        default=None,
        type=int,
        help="Override default number of adversarial steps taken by the defense.",
    )
    parser.add_argument(
        "--defense_targets",
        default=None,
        type=str,
        help="Different choices for target selection. Options: shuffle/sep-half/sep-1/sep-10",
    )
    parser.add_argument(
        "--friendly_noise_type",
        nargs="*",
        default=["friendly"],
        choices=["friendly", "uniform", "gaussian", "bernoulli"],
        help="Noise types used by the friendly defense.",
    )
    parser.add_argument(
        "--friendly_noise_eps",
        default=16.0,
        type=float,
        help="Noise strength in pixel space for random friendly defense variants.",
    )
    parser.add_argument(
        "--friendly_begin_epoch",
        default=5,
        type=int,
        help="Epoch to start applying precomputed friendly noise.",
    )
    parser.add_argument(
        "--friendly_epochs",
        default=20,
        type=int,
        help="Optimization epochs used to generate friendly noise.",
    )
    parser.add_argument(
        "--friendly_lr",
        default=100.0,
        type=float,
        help="Learning rate used while generating friendly noise.",
    )
    parser.add_argument(
        "--friendly_mu",
        default=1.0,
        type=float,
        help="Weight of the magnitude penalty in the friendly loss.",
    )
    parser.add_argument(
        "--friendly_clamp",
        default=16.0,
        type=float,
        help="Clamp bound (pixel space) for friendly perturbations.",
    )
    parser.add_argument(
        "--friendly_loss",
        default="KL",
        choices=["MSE", "KL"],
        help="Loss function used during friendly noise generation.",
    )

    # Filter defenses
    parser.add_argument(
        "--filter_defense",
        default="",
        type=str,
        help="Which filtering defense to use.",
        choices=["spectral_signatures", "deepknn", "activation_clustering"],
    )

    # Adaptive attack variants
    parser.add_argument(
        "--padversarial",
        default=None,
        type=str,
        help="Use adversarial steps during poison brewing.",
    )
    parser.add_argument(
        "--pmix",
        action="store_true",
        help="Use mixing during poison brewing [Uses the mixing specified in mixing_type].",
    )

    # Poison brewing:
    parser.add_argument("--attackoptim", default="signAdam", type=str)
    parser.add_argument("--attackiter", default=250, type=int)
    parser.add_argument("--init", default="randn", type=str)  # randn / rand
    parser.add_argument("--tau", default=0.1, type=float)
    parser.add_argument(
        "--scheduling", action="store_false", help="Disable step size decay."
    )
    parser.add_argument(
        "--target_criterion",
        default="cross-entropy",
        type=str,
        help="Loss criterion for target loss",
    )
    parser.add_argument(
        "--restarts", default=8, type=int, help="How often to restart the attack."
    )
    parser.add_argument(
        "--load_patch", default="", type=str, help="Path to load image for patch attack"
    )
    parser.add_argument(
        "--pbatch", default=512, type=int, help="Poison batch size during optimization"
    )
    parser.add_argument(
        "--pshuffle",
        action="store_true",
        help="Shuffle poison batch during optimization",
    )
    parser.add_argument(
        "--paugment",
        action="store_false",
        help="Do not augment poison batch during optimization",
    )
    parser.add_argument(
        "--data_aug",
        type=str,
        default="default",
        help="Mode of diff. data augmentation.",
    )

    # Poisoning algorithm changes
    parser.add_argument(
        "--full_data",
        action="store_true",
        help="Use full train data (instead of just the poison images)",
    )
    parser.add_argument(
        "--ensemble",
        default=1,
        type=int,
        help="Ensemble of networks to brew the poison on",
    )
    parser.add_argument(
        "--stagger",
        default=None,
        type=str,
        help="Stagger the network ensemble if it exists",
        choices=["firstn", "full", "inbetween"],
    )
    parser.add_argument(
        "--step", action="store_true", help="Optimize the model for one epoch."
    )
    parser.add_argument(
        "--max_epoch",
        default=None,
        type=int,
        help="Train only up to this epoch before poisoning.",
    )
    parser.add_argument(
        "--clean_train_epochs",
        default=90,
        type=int,
        help="Clean pre-poisoning training epochs used for the cached pretrain model. This is independent from downstream --scheduler choices.",
    )
    parser.add_argument(
        "--clean_train_scheduler",
        default="cosine",
        type=str.lower,
        choices=[
            "step",
            "linear",
            "none",
            "cosine",
            "cosine_warm",
            "reduce_on_plateau",
            "cyclic",
        ],
        help="LR scheduler used for the cached pretrain model. This stays independent from downstream --scheduler choices.",
    )

    # Use only a subset of the dataset:
    parser.add_argument(
        "--ablation",
        default=1.0,
        type=float,
        help="What percent of data (including poisons) to use for validation",
    )

    # Gradient Matching - Specific Options
    parser.add_argument(
        "--loss", default="similarity", type=str
    )  # similarity is stronger in  difficult situations

    # These are additional regularization terms for gradient matching. We do not use them, but it is possible
    # that scenarios exist in which additional regularization of the poisoned data is useful.
    parser.add_argument("--centreg", default=0, type=float)
    parser.add_argument("--normreg", default=0, type=float)
    parser.add_argument("--repel", default=0, type=float)

    # Specific Options for a metalearning recipe
    parser.add_argument("--nadapt", default=2, type=int, help="Meta unrolling steps")
    parser.add_argument(
        "--clean_grad",
        action="store_true",
        help="Compute the first-order poison gradient.",
    )

    # Validation behavior
    parser.add_argument(
        "--vruns",
        default=1,
        type=int,
        help="How often to re-initialize and check target after retraining",
    )
    parser.add_argument(
        "--vnet",
        default=None,
        type=lambda s: [str(item) for item in s.split(",")],
        help="Evaluate poison on this victim model. Defaults to --net",
    )
    parser.add_argument(
        "--retrain_from_init",
        action="store_true",
        help="Additionally evaluate by retraining on the same model initialization.",
    )
    parser.add_argument(
        "--skip_clean_training",
        action="store_true",
        help="Skip clean training. This is only suggested for attacks that do not depend on a clean model.",
    )

    # Optimization setup
    parser.add_argument(
        "--pretrained_model",
        action="store_true",
        help="Load pretrained models from torchvision, if possible [only valid for ImageNet].",
    )

    # Pretrain on a different dataset. This option is only relevant for finetuning/transfer:
    parser.add_argument(
        "--pretrain_dataset",
        default=None,
        type=str,
        choices=[
            "CIFAR10",
            "CIFAR100",
            "ImageNet",
            "ImageNet1k",
            "MNIST",
            "TinyImageNet",
        ],
    )
    parser.add_argument(
        "--optimization", default="conservative", type=str, help="Optimization Strategy"
    )
    # Strategy overrides:
    parser.add_argument(
        "--epochs",
        default=None,
        type=int,
        help="Override default epochs of --optimization strategy",
    )
    parser.add_argument(
        "--batch_size",
        default=None,
        type=int,
        help="Override default batch_size of --optimization strategy",
    )
    parser.add_argument(
        "--lr",
        default=None,
        type=float,
        help="Override default learning rate of --optimization strategy",
    )
    parser.add_argument(
        "--optimizer",
        default=None,
        type=str.lower,
        choices=["sgd", "sgd-basic", "adam", "adamw"],
        help="Override default optimizer of --optimization strategy",
    )
    parser.add_argument(
        "--scheduler",
        default=None,
        type=str.lower,
        choices=[
            "step",
            "linear",
            "none",
            "cosine",
            "cosine_warm",
            "reduce_on_plateau",
            "cyclic",
        ],
        help="Override default training LR scheduler.",
    )
    parser.add_argument(
        "--step_milestones",
        default=None,
        type=int,
        nargs="+",
        help="Epochs at which --scheduler step divides the learning rate by 10. "
        "Default: epochs/2.667, epochs/1.6 and epochs/1.142.",
    )
    parser.add_argument(
        "--lr_min",
        default=None,
        type=float,
        help="Final learning rate of --scheduler cosine and linear. Default: 0.",
    )
    parser.add_argument(
        "--noaugment",
        action="store_true",
        help="Do not use data augmentation during training.",
    )

    # Optionally, datasets can be stored as LMDB or within RAM:
    parser.add_argument("--lmdb_path", default=None, type=str)
    parser.add_argument(
        "--cache_dataset", action="store_true", help="Cache the entire thing :>"
    )

    # These options support the data poisoning benchmark.
    parser.add_argument(
        "--benchmark",
        default="",
        type=str,
        help="Path to benchmarking setup (pickle file)",
    )
    parser.add_argument(
        "--benchmark_idx", default=0, type=int, help="Index of benchmark test"
    )

    # Debugging:
    parser.add_argument("--dryrun", action="store_true")
    parser.add_argument(
        "--save",
        default=None,
        help="Export poisons into a given format. Options are full/limited/automl/numpy.",
    )

    # Distributed Computations
    parser.add_argument(
        "--local_rank",
        default=None,
        type=int,
        help="Distributed rank. This is an INTERNAL ARGUMENT! "
        "Only the launch utility should set this argument!",
    )

    parser.add_argument(
        "--sharpsigma", default=0.05, type=float, help="variance of sharpness"
    )
    parser.add_argument(
        "--wolfe",
        type=float,
        nargs=2,
        default=None,
        help="Wolfe conditions for line search c2 = wolfe[0], c1 = wolfe[1]",
    )
    parser.add_argument(
        "--wolfe_mgda",
        action="store_true",
        default=False,
        help="Use MGDA for CleanLabel Wolfe updates instead of the adversarial gradient.",
    )
    parser.add_argument(
        "--wolfe_adv_temperature",
        default=1.0,
        type=float,
        help="Temperature applied to adversarial logits before Wolfe adversarial loss.",
    )
    parser.add_argument(
        "--wolfe_max_iters",
        default=50,
        type=int,
        help="Maximum number of Wolfe backtracking trials per batch.",
    )
    parser.add_argument(
        "--wolfe_rho",
        default=0.8,
        type=float,
        help="Multiplicative Wolfe backtracking shrink factor.",
    )
    parser.add_argument(
        "--wolfe_stabilize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Dampen per-batch Wolfe learning-rate jumps with relative bounds and EMA smoothing.",
    )
    parser.add_argument(
        "--wolfe_scheduler_cap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clip Wolfe learning rates so they do not exceed the current base scheduler learning rate.",
    )
    parser.add_argument(
        "--wolfe_lr_min_factor",
        default=0.0,
        type=float,
        help="Smallest stabilized Wolfe LR as a factor of the previous Wolfe LR. Set 0 to disable the relative floor and keep failed Wolfe steps skipped.",
    )
    parser.add_argument(
        "--wolfe_lr_max_factor",
        default=1.0,
        type=float,
        help="Largest stabilized Wolfe LR as a factor of the previous Wolfe LR. Set 0 to disable the relative ceiling.",
    )
    parser.add_argument(
        "--wolfe_lr_ema",
        default=0.9,
        type=float,
        help="EMA weight on the previous Wolfe LR after clipping. 0 disables smoothing; larger values change more slowly.",
    )
    parser.add_argument(
        "--wolfe_min_lr",
        default=0.0,
        type=float,
        help="Absolute floor for the stabilized Wolfe LR.",
    )
    parser.add_argument(
        "--wolfe_fallback",
        default=None,
        choices=["schedule"],
        help="'schedule': use the accepted Wolfe step as is (no cap, no smoothing) when the search succeeds, "
        "and the predetermined fallback learning rate eta_j of --wolfe_fallback_rule otherwise "
        "(not a descent direction for the adversarial loss, or no Wolfe step found). "
        "Unset keeps the previous behaviour (fall back to the previous step size).",
    )
    parser.add_argument(
        "--wolfe_fallback_rule",
        default=None,
        choices=["const", "invsqrt", "inv", "invpow", "zero", "cosine", "linear", "geometric", "step", "previous"],
        help="Fallback learning rate eta_j, with j = k - k0 + 1 counted over all steps since the search started: "
        "const beta, invsqrt beta/sqrt(j), inv beta/j, invpow beta/j^q, zero 0, "
        "cosine beta (1 + cos(pi (j-1)/n))/2 and linear beta (1 - (j-1)/n) over the n steps of the search period, "
        "geometric beta rho^j (rho = --wolfe_fallback_power), step beta, beta/10, beta/100 over thirds of the period, "
        "previous the learning rate applied at the previous step.",
    )
    parser.add_argument(
        "--wolfe_fallback_beta",
        default=None,
        type=float,
        help="beta of the fallback rule. Unset uses the scheduler learning rate at the first search step.",
    )
    parser.add_argument(
        "--wolfe_fallback_power",
        default=None,
        type=float,
        help="q > 0 of the invpow fallback rule.",
    )
    parser.add_argument(
        "--wolfe_grow_factor",
        default=None,
        type=float,
        help="Factor by which the Wolfe search grows the step while only Armijo holds (unset: 2).",
    )
    parser.add_argument(
        "--wolfe_shrink_factor",
        default=None,
        type=float,
        help="Factor by which the search shrinks the step while Armijo fails and nothing is bracketed (unset: halving).",
    )
    parser.add_argument(
        "--wolfe_max_alpha_factor",
        default=None,
        type=float,
        help="Largest step the search tries, as a factor of its starting step (unset: 32).",
    )
    parser.add_argument(
        "--wolfe_min_alpha_factor",
        default=None,
        type=float,
        help="Smallest step the search tries, as a factor of its starting step (unset: 0.01).",
    )
    parser.add_argument(
        "--wolfe_geometric_bisection",
        default=None,
        action="store_true",
        help="Bisect a bracket at the geometric midpoint instead of the arithmetic one.",
    )
    parser.add_argument(
        "--wolfe_rule",
        default=None,
        choices=["weak", "strong", "goldstein", "armijo", "armijo_bounded", "exact", "never"],
        help="Acceptance rule of the LNA draft (unset: the original weak Wolfe search). weak/strong/goldstein with "
        "--wolfe_bounds are the bounded rules BW/BG; armijo is backtracking from the upper bound (AB); "
        "armijo_bounded only accepts steps within the bounds (AW); exact approximates the minimiser (E).",
    )
    parser.add_argument(
        "--wolfe_bounds",
        default=None,
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="Absolute step-size interval [LOW, HIGH] of the bounded rules (and the start of armijo).",
    )
    parser.add_argument(
        "--wolfe_ratio_r",
        default=None,
        type=float,
        help="Accept only if ||d_k|| >= r ||grad L_adv(theta_k)|| (the extra test of the Armijo rules).",
    )
    parser.add_argument(
        "--armijo_delta",
        default=None,
        type=float,
        help="Backtracking factor delta of the armijo rules (unset: 0.5).",
    )
    parser.add_argument(
        "--goldstein_c",
        default=None,
        type=float,
        help="Constant c < 1/2 of the Goldstein rule (unset: 0.25).",
    )
    parser.add_argument(
        "--wolfe_adv_eval",
        default=None,
        action="store_true",
        help="Evaluate the adversarial loss of the search in eval mode, with the BatchNorm statistics of the model "
        "at the search (unset: train mode with the statistics of the target batch).",
    )
    parser.add_argument(
        "--bn_freeze_epoch",
        default=None,
        type=int,
        help="From this epoch on, keep the BatchNorm running statistics fixed (momentum 0).",
    )
    parser.add_argument(
        "--wolfe_band",
        default=None,
        type=float,
        help="Band search: search the step in [eta_j / band, band * eta_j] around the fallback eta_j (needs --wolfe_rule).",
    )
    parser.add_argument(
        "--wolfe_fallback_clip",
        default=None,
        action="store_true",
        help="Clip the fallback learning rate into --wolfe_bounds (for the joint training/adversarial bound).",
    )
    parser.add_argument(
        "--diag_mu_epochs",
        default=None,
        nargs="+",
        type=int,
        help="At the start of these epochs, estimate mu = E[cos^2 1_S | theta] by Monte Carlo: with theta fixed, draw "
        "--diag_mu_batches minibatches and run each acceptance rule of --diag_mu_rules without updating.",
    )
    parser.add_argument(
        "--diag_mu_batches",
        default=None,
        type=int,
        help="Minibatches per Monte Carlo estimate of mu (unset: 128).",
    )
    parser.add_argument(
        "--diag_mu_rules",
        default=None,
        nargs="+",
        choices=["W", "AB", "AW", "BW"],
        help="Rules of the Monte Carlo estimate (unset: W AB AW BW). W unbounded weak Wolfe; AB backtracking Armijo "
        "from the scheduler LR with r = 0.01; AW Armijo within [LR/10, LR] with r = 0.01; BW weak Wolfe within [LR/10, LR].",
    )
    parser.add_argument(
        "--weight_decay",
        default=None,
        type=float,
        help="Override the weight decay of the --optimization strategy.",
    )
    parser.add_argument(
        "--linesearch_epoch",
        type=int,
        default=30,
        help="Epoch of starting Line Search with wolfe condition",
    )
    parser.add_argument(
        "--save_poison",
        type=str,
        default=None,
        help="Export poisons as a pt",
    )
    parser.add_argument(
        "--load_poison",
        type=str,
        default=None,
        help="Load poisons from a pt",
    )
    parser.add_argument(
        "--track_alignment",
        action="store_true",
        default=False,
        help="Record gradient cosine alignment diagnostics.",
    )
    parser.add_argument(
        "--track_step_lrs",
        action="store_true",
        default=False,
        help="Record per-optimizer-step learning-rate diagnostics in run stats; use --stats_path to write them.",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help=(
            "Store each validation run here with Wolfe-condition diagnostics of every applied step. "
            "Runs already stored with the same settings, poison and seeds are not repeated."
        ),
    )
    parser.add_argument(
        "--diag_start_epoch",
        type=int,
        default=0,
        help="First epoch with adversarial-gradient measurements. Step sizes are always recorded.",
    )
    parser.add_argument(
        "--diag_c1",
        type=float,
        default=None,
        help="Armijo constant of the diagnostics. Defaults to the --wolfe value or 1e-4.",
    )
    parser.add_argument(
        "--diag_c2",
        type=float,
        default=None,
        help="Curvature constant of the diagnostics. Defaults to the --wolfe value or 0.9.",
    )
    parser.add_argument(
        "--diag_full_grad_every",
        type=int,
        default=0,
        help="Measure full clean and poison gradients every this many epochs, and in the last epoch. 0 disables this.",
    )
    parser.add_argument(
        "--diag_save_final_params",
        action="store_true",
        default=False,
        help="Save each validation run's final parameters for trajectory comparisons.",
    )
    parser.add_argument(
        "--run_revision",
        type=str,
        default="",
        help="Label that makes stored runs distinct, e.g. to repeat an experiment after a code change.",
    )
    parser.add_argument(
        "--lr_replay_condition",
        type=str,
        default=None,
        help="Replay the step sizes stored in --data_root for this --name instead of the scheduler's.",
    )
    parser.add_argument(
        "--lr_replay_mode",
        type=str,
        default="exact",
        choices=["exact", "epoch_shuffle", "epoch_mean"],
        help="exact: same sequence. epoch_shuffle: placebo, shuffled within each epoch. epoch_mean: per-epoch mean.",
    )
    parser.add_argument(
        "--lr_replay_run_offset",
        type=int,
        default=0,
        help="Replay the sequence of validation run (run index + offset) mod --vruns, e.g. to test it on other seeds.",
    )
    parser.add_argument(
        "--stats_path",
        type=str,
        default=None,
        help="Write per-epoch run statistics to this JSON file or directory.",
    )
    parser.add_argument(
        "--only_brew",
        action="store_true",
        default=False,
        help="create only poisons",
    )
    parser.add_argument(
        "--save_pretrained_model",
        type=str,
        default=None,
        help="Save the pretrained model",
    )
    parser.add_argument(
        "--load_pretrained_model",
        type=str,
        default=None,
        help="Load the pretrained model",
    )
    return parser
