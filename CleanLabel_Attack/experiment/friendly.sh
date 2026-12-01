OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 NUMEXPR_NUM_THREADS=10

uv run brew_poison.py  --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10 --load_pretrained_model ResNet18_CIFAR10  --poisonkey 0 --pmix --vruns 8 --epochs 40  >>  brew.log  2>&1
uv run brew_poison.py  --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10 --load_pretrained_model ResNet18_CIFAR10  --poisonkey 1 --pmix --vruns 8 --epochs 40  >>  brew.log  2>&1
uv run brew_poison.py  --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10 --load_pretrained_model ResNet18_CIFAR10  --poisonkey 2 --pmix --vruns 8 --epochs 40  >>  brew.log  2>&1
uv run brew_poison.py  --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10 --load_pretrained_model ResNet18_CIFAR10  --poisonkey 3 --pmix --vruns 8 --epochs 40  >>  brew.log  2>&1
uv run brew_poison.py  --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10 --load_pretrained_model ResNet18_CIFAR10  --poisonkey 4 --pmix --vruns 8 --epochs 40  >>  brew.log  2>&1
uv run brew_poison.py  --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10 --load_pretrained_model ResNet18_CIFAR10  --poisonkey 5 --pmix --vruns 8 --epochs 40  >>  brew.log  2>&1
uv run brew_poison.py  --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10 --load_pretrained_model ResNet18_CIFAR10  --poisonkey 6 --pmix --vruns 8 --epochs 40  >>  brew.log  2>&1
uv run brew_poison.py  --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10 --load_pretrained_model ResNet18_CIFAR10  --poisonkey 7 --pmix --vruns 8 --epochs 40  >>  brew.log  2>&1
uv run brew_poison.py  --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10 --load_pretrained_model ResNet18_CIFAR10  --poisonkey 8 --pmix --vruns 8 --epochs 40  >>  brew.log  2>&1
uv run brew_poison.py  --defense_type friendly --friendly_noise_type friendly bernoulli --net ResNet18 --dataset CIFAR10 --load_pretrained_model ResNet18_CIFAR10  --poisonkey 9 --pmix --vruns 8 --epochs 40  >>  brew.log  2>&1
