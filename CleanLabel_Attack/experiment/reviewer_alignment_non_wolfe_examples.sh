#!/usr/bin/env bash
# set -euo pipefail

mkdir -p reviewer_stats/alignment_examples_non_wolfe tables/alignment_examples_non_wolfe

# # budget=0.005, eps=32
# python brew_poison.py --name reviewer_lr_step_b0p005_e8 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.005 --eps 32 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/step_b0p005_e8.jsonl --track_alignment --scheduler linear --lr 0.1
# python brew_poison.py --name reviewer_lr_cosine_b0p005_e8 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.005 --eps 32 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/cosine_b0p005_e8.jsonl --track_alignment --scheduler cosine --lr 0.1

# # budget=0.005, eps=16
# python brew_poison.py --name reviewer_lr_step_b0p005_e16 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.005 --eps 16 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/step_b0p005_e16.jsonl --track_alignment --scheduler linear --lr 0.1
# python brew_poison.py --name reviewer_lr_cosine_b0p005_e16 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.005 --eps 16 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/cosine_b0p005_e16.jsonl --track_alignment --scheduler cosine --lr 0.1

# # budget=0.01, eps=32
# python brew_poison.py --name reviewer_lr_step_b0p01_e8 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.01 --eps 32 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/step_b0p01_e8.jsonl --track_alignment --scheduler linear --lr 0.1
# python brew_poison.py --name reviewer_lr_cosine_b0p01_e8 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.01 --eps 32 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/cosine_b0p01_e8.jsonl --track_alignment --scheduler cosine --lr 0.1

# budget=0.01, eps=16
python brew_poison.py --name reviewer_lr_step_b0p01_e16 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.01 --eps 16 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/step_b0p01_e16.jsonl --track_alignment --scheduler linear --lr 0.1
python brew_poison.py --name reviewer_lr_cosine_b0p01_e16 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.01 --eps 16 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/cosine_b0p01_e16.jsonl --track_alignment --scheduler cosine --lr 0.1

# budget=0.02, eps=32
python brew_poison.py --name reviewer_lr_step_b0p02_e8 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.02 --eps 32 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/step_b0p02_e8.jsonl --track_alignment --scheduler linear --lr 0.1
python brew_poison.py --name reviewer_lr_cosine_b0p02_e8 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.02 --eps 32 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/cosine_b0p02_e8.jsonl --track_alignment --scheduler cosine --lr 0.1

# budget=0.02, eps=16
python brew_poison.py --name reviewer_lr_step_b0p02_e16 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.02 --eps 16 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/step_b0p02_e16.jsonl --track_alignment --scheduler linear --lr 0.1
python brew_poison.py --name reviewer_lr_cosine_b0p02_e16 --net ResNet18 --dataset CIFAR10 --recipe gradient-matching --budget 0.02 --eps 16 --poisonkey 6 --pmix --epochs 40 --vruns 4 --load_pretrained_model ResNet18_CIFAR10 --table_path tables/alignment_examples_non_wolfe/ --stats_path reviewer_stats/alignment_examples_non_wolfe/cosine_b0p02_e16.jsonl --track_alignment --scheduler cosine --lr 0.1
