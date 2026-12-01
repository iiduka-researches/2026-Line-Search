# Clean-Label Data Poisoning Attack

## USAGE:

The cmd-line script ```brew_poison.py``` can be run with default parameters to get a first impression for a ResNet18 on CIFAR10 with some ``--recipe`` for a poisoning attack, such as ```--recipe gradient-matching```.

### Cmd-Line Interface Usage:

The cmd-script features a ton of arguments, most of which are very optional. Important parameters are:
* ```--net```: Choose the neural network that is being poisoned. Current options:
    - *CIFAR/MNIST*: ```ResNet-``` variants including WideResNets via ```ResNet-DEPTH-WIDTH```, a ```ConvNet```, ```Linear```, ```VGG``` variants
    - *ImageNet*: All torchvision models (https://pytorch.org/docs/stable/torchvision/models.html), ```Linear``` and EfficientNet
* ```--dataset```: Choose the dataset from (currently) ```CIFAR10```, ```CIFAR100```, ```MNIST``` and ```ImageNet```
* ```--threatmodel```: Poisoning can work in a variety of threat models. Options: ```single-class```, ```third-party``` and ```random-subset```
* ```--scenario```: Whether to attack in the from-scratch, finetuning or transfer scenario.

* ```--eps```, ```--budget``` and ```--targets``` control the strength of the attack

* ```--ensemble``` controls the number of networks used to brew the poison.

* ```--wolfe``` value of the Wolfe condition.


All possible arguments can be found under ```forest/options.py```.

## Attacks
Attacks are controlled by the ``--recipe`` argument, which can be one of
* ``gradient-matching``
* ``watermark``
* ``poison-frogs``
* ``metapoison``
* ``hidden-trigger``
* ``convex-polytope``
* ``bullseye``
* ``patch``

or one of the variations mentioned in ``forest/options.py``, for example ``gradient-matching-private`` to adaptively attack DP-SGD defenses.

## Using the Wolfe Line-Search
Chose values of the Wolfe condition $c1$ and $c2$ and specify the epoch at which to begin the line search.

```--wolfe 0.9 1e-4 --linesearch_epoch 25```

See `docs/theory_experiments.md` for what the search actually applies to the optimizer.

## Reproducible validation runs and theory experiments
`--vruns N` trains `N` models whose seeds are derived from `--vseed` (default 0), the poison key and the
run index, so the same run sees the same initial weights, minibatches and augmentations under every
learning-rate policy. With `--data_root`, each run is stored there under an id derived from its settings,
poison and seeds, and stored runs are not repeated. See `docs/theory_experiments.md`.

## Defenses
### Filtering Defenses
To apply filter defenses, supply the argument ``--filter_defense`` with one of ``spectral_signatures, deepknn, activation_clustering``.

### Data Augmentation Defenses
To apply defenses through strong data augmentations (https://arxiv.org/abs/2103.02079) that mix data, use ``--mixing_method`` and provide a data augmentation argument,
such as ``Cutout,Mixup,CutMix,Maxup-Cutout,8way-mixup`` or variations thereof. The mixing of label information can be disabled by ``--mixing_disable_correction``. This defense can be easily incorporated into a different codebase using only the file ``forest/data/mixing_data_augmentations.py``.

### Differential Privacy Defenses
Supply the arguments ``--gradient_noise`` and ``--gradient_clip``.


### Adversarial Defenses
To apply defenses based on adversarial training (https://arxiv.org/abs/2102.13624), call the same code with the additional arguments ``--optimization defensive --defense_type adversarial-wb-recombine``, i.e.
```
python brew_poison --net Resnet18 --recipe gradient-matching --restarts 1 --optimization defensive --defense_type adversarial-wb-recombine
```

The `--defense_type` argument can be broken up into components, to ablate parts of the defense. Replacing the middle part `-wb-` (standing for Witches' Brew, i.e. gradient matching) with another attack, e.g. `-fc-` (for feature collision), allows for a different attack to be used during the defense.

### Data Augmentation
* cutout
* mixup
* cutmix

## Example ImageNet

```python -u brew_poison.py --wolfe 0.9 1e-4 --linesearch_epoch 25 --net ResNet50 --pretrained --dataset ImageNet --data_path /your/imagenet/path```

```bash
DOCKER_BUILDKIT=1 docker build -t poison --progress=plain --ssh default .
docker compose run --rm poison python brew_poison.py --dryrun
```
