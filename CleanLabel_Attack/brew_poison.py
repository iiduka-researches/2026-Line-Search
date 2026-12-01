"""General interface script to launch poisoning jobs.

This script is the multi-functional central interface to the forest library.
Skipping this script [unfortunately] requires spoofing the config args structure given in options.py .

This script goes through the following steps:
1) Load a dataset and generate a test example [this includes choosing which targets to poison with which poisons]
2) Pretrain or download a clean model.
3) Brew poisoned data for the given dataset. Often by taking the pretrained model into account.
3b) Optionally: Attempt to remove poisoned data by filtering. This may entail another model training
4) "Validate" the effect of the poisoned data by training a new model.
5) Record tabular information about the experiment and optionally export poisoned data into various formats.

- All model trainings can optionally include robust training by "adversarial poisoning" which reduces poison success.
- For finetuning/transfer settings, the pretrained model from 2) is used as a "base model" and later trainings only retrain
  starting from this base model.
"""

import datetime
import os
import time

import forest
import torch
from forest.filtering_defenses import get_defense

torch.set_num_threads(10)
torch.set_num_interop_threads(10)

torch.backends.cudnn.benchmark = forest.consts.BENCHMARK
torch.multiprocessing.set_sharing_strategy(forest.consts.SHARING_STRATEGY)

# Parse input arguments
args = forest.options().parse_args()
# 100% reproducibility?
if args.deterministic:
    forest.utils.set_deterministic()

if __name__ == "__main__":
    setup = forest.utils.system_startup(args)

    model = forest.Victim(args, setup=setup)
    data = forest.Kettle(
        args,
        model.defs.batch_size,
        model.defs.augmentations,
        model.defs.mixing_method,
        setup=setup,
    )
    witch = forest.Witch(args, setup=setup)
    witch.patch_targets(data)

    # Pretrain cache compatibility is defined by the dedicated clean-train
    # settings, not by downstream retraining / validation scheduler choices.
    effective_clean_train_epochs = args.clean_train_epochs
    effective_clean_train_scheduler = args.clean_train_scheduler

    cache_extra = dict(
        clean_train_epochs_effective=effective_clean_train_epochs,
        clean_train_scheduler_effective=effective_clean_train_scheduler,
    )
    pretrain_cache_metadata = forest.utils.build_pretrain_cache_metadata(
        args, extra=cache_extra
    )
    poison_cache_metadata = forest.utils.build_poison_cache_metadata(
        args,
        extra={**cache_extra, "poison_init_seed": getattr(data, "init_seed", None)},
    )
    poison_cache_path = (
        args.poison_path if forest.utils.is_cache_file_path(args.poison_path) else None
    )
    pretrain_cache_hit = False
    pretrain_cache_saved = False
    poison_cache_hit = False
    poison_cache_saved = False

    start_time = time.time()
    stats_clean = None
    if args.load_poison is not None:
        path = args.load_poison
        poison_delta = torch.load(path, map_location=setup["device"])
        print(f"Poison delta loaded from {path}")
        needs_clean_model = args.filter_defense != "" or args.scenario in [
            "transfer",
            "finetuning",
        ]
        if needs_clean_model and args.pretrain_path is not None and os.path.exists(args.pretrain_path):
            model.load_checkpoint(
                args.pretrain_path, pretrain_cache_metadata, strict=args.cache_strict
            )
            pretrain_cache_hit = True
    elif poison_cache_path is not None and os.path.exists(poison_cache_path):
        poison_delta, _ = data.load_poison_cache(
            poison_cache_path, poison_cache_metadata, strict=args.cache_strict
        )
        poison_cache_hit = True
        needs_clean_model = args.filter_defense != "" or args.scenario in [
            "transfer",
            "finetuning",
        ]
        if needs_clean_model:
            if args.pretrain_path is None or not os.path.exists(args.pretrain_path):
                raise FileNotFoundError(
                    "Poison cache hit skips clean training, but this run needs a clean model. "
                    "Provide an existing --pretrain_path."
                )
            model.load_checkpoint(
                args.pretrain_path, pretrain_cache_metadata, strict=args.cache_strict
            )
            pretrain_cache_hit = True
    else:
        if args.pretrained_model:
            print("Loading pretrained model...")
            model.save_feature_representation()
        elif args.skip_clean_training:
            print("Skipping clean training...")
        elif args.pretrain_path is not None and os.path.exists(args.pretrain_path):
            model.load_checkpoint(
                args.pretrain_path, pretrain_cache_metadata, strict=args.cache_strict
            )
            pretrain_cache_hit = True
        elif args.load_pretrained_model is not None:
            os.makedirs("./pretrained_model", exist_ok=True)
            path = os.path.join("./pretrained_model", f"{args.load_pretrained_model}.pth")
            print(f"Loading pretrained model from {path}")
            model.model.load_state_dict(torch.load(path, map_location=setup["device"]))
            model.save_feature_representation()
        else:
            print("Training clean model from scratch...")
            stats_clean = model.train(
                data,
                max_epoch=effective_clean_train_epochs,
                epochs_override=effective_clean_train_epochs,
                scheduler_override=effective_clean_train_scheduler,
            )
            if args.pretrain_path is not None and not args.dryrun:
                model.save_checkpoint(
                    args.pretrain_path,
                    pretrain_cache_metadata,
                    overwrite=args.overwrite_cache,
                )
                pretrain_cache_saved = True
            elif args.pretrain_path is not None:
                print(f"Dry run: would save pretrain checkpoint to {args.pretrain_path}.")
            if args.save_pretrained_model is not None:
                os.makedirs("./pretrained_model", exist_ok=True)
                path = os.path.join("./pretrained_model", f"{args.save_pretrained_model}.pth")
                torch.save(model.model.state_dict(), path)
                print(f"Clean model saved to {path}")

        train_time = time.time()
        poison_delta = witch.brew(model, data)
        if args.save_poison is not None:
            path = args.save_poison
            torch.save(poison_delta, path)
            print(f"Poison delta saved to {path}")
        if poison_cache_path is not None and not args.dryrun:
            data.save_poison_cache(
                poison_cache_path,
                poison_delta,
                poison_cache_metadata,
                overwrite=args.overwrite_cache,
            )
            poison_cache_saved = True
        elif poison_cache_path is not None:
            print(f"Dry run: would save poison cache to {poison_cache_path}.")
    if args.load_poison is not None or poison_cache_hit:
        train_time = time.time()

    brew_time = time.time()

    if args.only_brew is not True:
    # Optional: apply a filtering defense
        if args.filter_defense != "":
            # Crucially any filtering defense would not have access to the final clean model used by the attacker,
            # as such we need to retrain a poisoned model to use as basis for a filter defense if we are in the from-scratch
            # setting where no pretrained feature representation is available to both attacker and defender
            if args.scenario == "from-scratch":
                model.validate(data, poison_delta)
            print("Attempting to filter poison images...")
            defense = get_defense(args)
            clean_ids = defense(data, model, poison_delta)
            poison_ids = set(range(len(data.trainset))) - set(clean_ids)
            removed_images = len(data.trainset) - len(clean_ids)
            removed_poisons = len(set(data.poison_ids.tolist()) & poison_ids)

            data.reset_trainset(clean_ids)
            print(
                f"Filtered {removed_images} images out of {len(data.trainset.dataset)}. {removed_poisons} were poisons."
            )
            filter_stats = dict(
                removed_poisons=removed_poisons, removed_images_total=removed_images
            )
        else:
            filter_stats = dict()

        if not args.pretrained_model and args.retrain_from_init:
            # retraining from the same seed is incompatible --pretrained as we do not know the initial seed..
            stats_rerun = model.retrain(data, poison_delta)
        else:
            stats_rerun = None

        if args.vnet is not None:  # Validate the transfer model given by args.vnet
            train_net = args.net
            args.net = args.vnet
            if args.vruns > 0:
                model = forest.Victim(
                    args, setup=setup
                )  # this instantiates a new model with a different architecture
                stats_results = model.validate(data, poison_delta)
            else:
                stats_results = None
            args.net = train_net
        else:  # Validate the main model
            if args.vruns > 0:
                stats_results = model.validate(data, poison_delta)
            else:
                stats_results = None
    else:
        (stats_clean, stats_rerun, stats_results) = (None, None, None)
        filter_stats = dict()
        print("Only poisoning, skipping filtering and validation.")
    test_time = time.time()

    timestamps = dict(
        train_time=str(datetime.timedelta(seconds=train_time - start_time)).replace(
            ",", ""
        ),
        brew_time=str(datetime.timedelta(seconds=brew_time - train_time)).replace(
            ",", ""
        ),
        test_time=str(datetime.timedelta(seconds=test_time - brew_time)).replace(
            ",", ""
        ),
        clean_train_epochs_effective=effective_clean_train_epochs,
        clean_train_scheduler_effective=effective_clean_train_scheduler,
        pretrain_cache_hit=pretrain_cache_hit,
        pretrain_cache_saved=pretrain_cache_saved,
        poison_cache_hit=poison_cache_hit,
        poison_cache_saved=poison_cache_saved,
        pretrain_path=args.pretrain_path or "",
        poison_cache_path=poison_cache_path or "",
    )
    # Save run to table
    if args.only_brew is not True:
        results = (stats_clean, stats_rerun, stats_results)
        forest.utils.record_results(
            data,
            witch.stat_optimal_loss,
            results,
            args,
            model.defs,
            model.model_init_seed,
            extra_stats={**filter_stats, **timestamps},
        )
        forest.utils.save_run_stats(
            data,
            results,
            args,
            model.defs,
            model.model_init_seed,
            extra_stats={
                **filter_stats,
                **timestamps,
                "validation_runs": getattr(model, "validation_runs", []),
            },
        )

    # Export
    if args.save is not None:
        data.export_poison(poison_delta, path=args.poison_path, mode=args.save)


    print(datetime.datetime.now().strftime("%A, %d. %B %Y %I:%M%p"))
    print("---------------------------------------------------")
    print(
        f"Finished computations with train time: {str(datetime.timedelta(seconds=train_time - start_time))}"
    )
    print(
        f"--------------------------- brew time: {str(datetime.timedelta(seconds=brew_time - train_time))}"
    )
    print(
        f"--------------------------- test time: {str(datetime.timedelta(seconds=test_time - brew_time))}"
    )
    print("-------------Job finished.-------------------------")
