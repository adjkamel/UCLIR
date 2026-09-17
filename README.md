# UCLIR

This repository contains the code of the paper: **UCLIR: Unsupervised Continual Learning using Independent Representations**.

The method learns several small, independent complementary representations with
per-branch autoencoders and regularizes each one independently with EWC. Two
encoder structures are provided: **LevelNets** (depth-wise, 3 branches) and
**SideNets** (space-wise, 5 patch branches). Evaluation uses a linear classifier
under two protocols: **CIL** (class-incremental) and **TIL** (task-incremental).

## Environment

* Python 3.8+
* PyTorch (with CUDA if available; the code falls back to CPU automatically)
* torchvision, numpy, scikit-learn, pandas, Pillow

## Data

MNIST Digits and CIFAR-10 must follow the hierarchy below, with images in PNG format:

```
mnistD/
    train/
       0/
       1/
       ...
    test/
       0/
       1/
       ...
cifar10/
    train/
       airplane/
       automobile/
       ...
    test/
       airplane/
       automobile/
       ...
```

For **5-Datasets**, each dataset (MNIST, notMNIST, SVHN, Fashion-MNIST, CIFAR-10)
must follow the same folder format. Put all training class folders of all datasets
into one `train/` folder and all testing class folders into one `test/` folder.
Because notMNIST shares class names with MNIST, rename its class folders as
`n0, n1, ..., n9`. The result is treated as a single dataset with 5 tasks:

```
five_data/
    train/
       0/ 1/ ...            # MNIST
       n0/ n1/ ...          # notMNIST
       A/ B/ ...            # SVHN (letters as named)
       Tshirt_top/ Trouser/ ...   # Fashion-MNIST
       airplane/ automobile/ ...  # CIFAR-10
    test/
       (same structure)
```

For **Tiny ImageNet**, class folders are named `0` to `199` (200 classes):

```
tinyImagenet/
    train/
       0/ 1/ ... 199/
    test/
       0/ 1/ ... 199/
```

## Overview of the workflow

The code is run in two stages, both through `main.py`:

1. **Continual representation learning** — train the independent autoencoders
   task by task with EWC. Produces per-seed, per-task checkpoints in
   `checkpoints/`.
2. **Evaluation** — freeze the learned representations and train a linear
   classifier for CIL and/or TIL. Produces per-seed accuracy results in
   `results/`.

Both stages accept command-line arguments (no need to edit the source), and both
run over one or more random **seeds** in a single call.

Create the output folders once (they are also created automatically on first run):

```
mkdir -p checkpoints results
```

## Command-line arguments

| Argument | Default | Description |
|---|---|---|
| `--experiment` | `3` | Dataset: `1`=5-Splits MNIST, `2`=5-Datasets, `3`=5-Splits CIFAR-10, `4`=10-Splits Tiny ImageNet |
| `--encoder` | `SideNets` | Encoder: `LevelNets` or `SideNets` |
| `--lear_rep` / `--no-lear_rep` | on | Train the autoencoders (representation learning) |
| `--eval` / `--no-eval` | off | Run evaluation |
| `--CIL` / `--no-CIL` | on | Evaluate class-incremental learning |
| `--TIL` / `--no-TIL` | off | Evaluate task-incremental learning |
| `--seeds` | `0 1 2 3 4` | List of random seeds to run |
| `--lamb` | `2.0` | EWC lambda |
| `--epochs_rep` | `50` | Epochs for training the autoencoders |
| `--epochs_cil` | `150` | Epochs for the CIL linear classifier |
| `--epochs_til` | `150` | Epochs for the TIL linear classifier |
| `--batch` | `32` | Batch size |
| `--lr_rep` | `0.001` | Learning rate for the autoencoders |
| `--lr_cil` | `1e-3` | Learning rate for the CIL classifier |
| `--lr_til` | `1e-3` | Learning rate for the TIL classifier |

Notes:
* When `--eval` is set, at least one of `--CIL` / `--TIL` must be enabled.
* The evaluation stage loads the checkpoint that matches each seed, so training
  and evaluation must be launched with the **same `--experiment`, `--encoder`,
  and `--seeds`**.

## Running across seeds

`--seeds` takes a list; the whole pipeline runs once per seed. For example,
`--seeds 0 1 2 3 4` runs five independent seeds and reports the per-seed accuracy
plus the mean and standard deviation across seeds.

### Step 1 — Continual representation learning (train, no evaluation)

Train the autoencoders for all seeds. Change `--experiment` (1/2/3/4) and
`--encoder` (`LevelNets` / `SideNets`) as needed:

```
python main.py --experiment 3 --encoder SideNets --lear_rep --no-eval --seeds 0 1 2 3 4
```

This writes checkpoints named by encoder, experiment, seed, and task, e.g.:

```
checkpoints/SideNets_exp3_seed0_task1.pth
...
checkpoints/SideNets_exp3_seed4_task5.pth
```

### Step 2 — Evaluation (linear classifier, CIL and/or TIL)

Freeze the representations and train the linear classifier. Enable the protocols
you want.

CIL only:

```
python main.py --experiment 3 --encoder SideNets --no-lear_rep --eval --CIL --no-TIL --seeds 0 1 2 3 4
```

TIL only:

```
python main.py --experiment 3 --encoder SideNets --no-lear_rep --eval --TIL --no-CIL --seeds 0 1 2 3 4
```

Both CIL and TIL in one pass (reuses the same checkpoints, no retraining):

```
python main.py --experiment 3 --encoder SideNets --no-lear_rep --eval --CIL --TIL --seeds 0 1 2 3 4
```

### Run both stages together

Train, then evaluate, in a single command (evaluation only starts if training
finishes successfully):

```
python main.py --experiment 3 --encoder SideNets --lear_rep --no-eval --seeds 0 1 2 3 4 && \
python main.py --experiment 3 --encoder SideNets --no-lear_rep --eval --CIL --TIL --seeds 0 1 2 3 4
```

### Visualization of heatmaps of early classes across tasks


```
python viz_forgetting.py --experiment 1 --seed 0    # source_task=1, eval_tasks=1 2 3 4 5
python viz_forgetting.py --experiment 3 --seed 0    # source_task=1, eval_tasks=1 2 3 4 5
python viz_forgetting.py --experiment 4 --seed 0    # source_task=3, eval_tasks=3 5 7 10
```

## Outputs

**Checkpoints** (`checkpoints/`) — one file per encoder, experiment, seed, and
task: `{Encoder}_exp{E}_seed{S}_task{T}.pth`. Seeds are namespaced in the
filename, so all seeds coexist in one folder and each is evaluated on its own
checkpoint.

**Results** (`results/`):
* `exp{E}_{Encoder}.log` — the full terminal output. The training run and the
  evaluation run append to the same log.
* `exp{E}_{Encoder}_CIL.json` and/or `exp{E}_{Encoder}_TIL.json` — one JSON per
  evaluated protocol, containing:
  * `per_seed` — per-task accuracy after each task and the per-seed average;
  * `overall_average` and `overall_std` — the mean and standard deviation across
    seeds.

For example, `results/exp3_SideNets_CIL.json` holds the CIFAR-10 SideNets CIL
results averaged over the requested seeds.
