OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 NUMEXPR_NUM_THREADS=10

uv run brew_poison.py --wolfe 0.9 1e-4 --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10  --poisonkey 0 --pmix --vruns 8 --epochs 40 --linesearch_epoch 15 > brew_wolfe.log 2>&1
uv run brew_poison.py --wolfe 0.9 1e-4 --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10  --poisonkey 1 --pmix --vruns 8 --epochs 40 --linesearch_epoch 15 >> brew_wolfe.log 2>&1
uv run brew_poison.py --wolfe 0.9 1e-4 --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10  --poisonkey 2 --pmix --vruns 8 --epochs 40 --linesearch_epoch 15 >> brew_wolfe.log 2>&1
uv run brew_poison.py --wolfe 0.9 1e-4 --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10  --poisonkey 3 --pmix --vruns 8 --epochs 40 --linesearch_epoch 15 >> brew_wolfe.log 2>&1
uv run brew_poison.py --wolfe 0.9 1e-4 --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10  --poisonkey 4 --pmix --vruns 8 --epochs 40 --linesearch_epoch 15 >> brew_wolfe.log 2>&1
uv run brew_poison.py --wolfe 0.9 1e-4 --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10  --poisonkey 5 --pmix --vruns 8 --epochs 40 --linesearch_epoch 15 >> brew_wolfe.log 2>&1
uv run brew_poison.py --wolfe 0.9 1e-4 --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10  --poisonkey 6 --pmix --vruns 8 --epochs 40 --linesearch_epoch 15 >> brew_wolfe.log 2>&1
uv run brew_poison.py --wolfe 0.9 1e-4 --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10  --poisonkey 7 --pmix --vruns 8 --epochs 40 --linesearch_epoch 15 >> brew_wolfe.log 2>&1
uv run brew_poison.py --wolfe 0.9 1e-4 --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10  --poisonkey 8 --pmix --vruns 8 --epochs 40 --linesearch_epoch 15 >> brew_wolfe.log 2>&1
uv run brew_poison.py --wolfe 0.9 1e-4 --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10  --poisonkey 9 --pmix --vruns 8 --epochs 40 --linesearch_epoch 15 >> brew_wolfe.log 2>&1
