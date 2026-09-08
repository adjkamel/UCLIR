
import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader
from dataloader import create_continual_loaders
from train_test import *
from models import LevelNets, SideNets

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CHECKPOINTS = Path("./checkpoints")
CHECKPOINTS.mkdir(exist_ok=True)
RESULTS = Path("./results")
RESULTS.mkdir(exist_ok=True)


# Tee: mirror everything printed to the terminal into a log file as well.
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


# Command line arguments (defaults taken from the README)
def parse_args():
    parser = argparse.ArgumentParser(
        description="UCLIR: Unsupervised Continual Learning using Independent Representations"
    )
    parser.add_argument("--experiment", type=int, default=3,
                        help="1=5MNIST, 2=5Datasets, 3=cifar-10, 4=Tiny ImageNet")
    parser.add_argument("--encoder", type=str, default="SideNets",
                        choices=["LevelNets", "SideNets"],
                        help="Encoder architecture: LevelNets or SideNets")
    parser.add_argument("--lear_rep", action="store_true", default=True,
                        help="Train autoencoders for representation learning")
    parser.add_argument("--no-lear_rep", dest="lear_rep", action="store_false",
                        help="Disable representation learning")
    parser.add_argument("--eval", action="store_true", default=False,
                        help="Run evaluation")
    parser.add_argument("--no-eval", dest="eval", action="store_false",
                        help="Disable evaluation")

    # Evaluation scenarios. When --eval is set, at least one of these must be on.
    parser.add_argument("--CIL", action="store_true", default=True,
                        help="Evaluate Class-Incremental Learning (CIL)")
    parser.add_argument("--no-CIL", dest="CIL", action="store_false",
                        help="Disable CIL evaluation")
    parser.add_argument("--TIL", action="store_true", default=False,
                        help="Evaluate Task-Incremental Learning (TIL)")
    parser.add_argument("--no-TIL", dest="TIL", action="store_false",
                        help="Disable TIL evaluation")

    parser.add_argument("--lamb", type=float, default=2.0,
                        help="EWC lambda")
    parser.add_argument("--epochs_rep", type=int, default=50,
                        help="Epochs for training the autoencoders")
    parser.add_argument("--epochs_cil", type=int, default=150,
                        help="Epochs for training the linear classifier for CIL")
    parser.add_argument("--epochs_til", type=int, default=150,
                        help="Epochs for training the linear classifier for TIL")
    parser.add_argument("--batch", type=int, default=32,
                        help="Batch size")
    parser.add_argument("--lr_rep", type=float, default=0.001,
                        help="Learning rate for training the autoencoders")
    parser.add_argument("--lr_cil", type=float, default=1e-3,
                        help="Learning rate for the linear classifier (CIL)")
    parser.add_argument("--lr_til", type=float, default=1e-3,
                        help="Learning rate for the linear classifier (TIL)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                        help="List of random seeds to run (e.g. --seeds 0 1 2 3 4)")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def result_stub(args, scenario):
    # json files: exp{E}_{encoder}_{scenario}  (scenario in {CIL, TIL})
    return f"exp{args.experiment}_{args.encoder}_{scenario}"


def log_stub(args):
    # single log per experiment/encoder, shared by training and all eval scenarios
    return f"exp{args.experiment}_{args.encoder}"


def print_config(args):
    print("Experiment ID     :", args.experiment)
    print("Datasets:")
    print("\n1 : 5-Splits MNIST")
    print("\n2 : 5-Datasets")
    print("\n3 : 5-Splits CIFAR-10")
    print("\n4 : 10-Splits Tiny ImageNet")
    print("\nEncoder         :", args.encoder)
    print("\nRepresentation :", args.lear_rep)
    print("\nEvaluation Mode:", args.eval)
    print("\nCIL Enabled:", args.CIL)
    print("\nTIL Enabled:", args.TIL)
    print("\nLambda:", args.lamb)
    print("\nEpochs (Rep):", args.epochs_rep)
    print("\nEpochs (CIL):", args.epochs_cil)
    print("\nEpochs (TIL):", args.epochs_til)
    print("\nBatch size:", args.batch)
    print("\nLR (Rep):", args.lr_rep)
    print("\nLR (CIL):", args.lr_cil)
    print("\nLR (TIL):", args.lr_til)
    print("\nSeeds:", args.seeds)


##########################################

def get_model(name, grayscale=True, feat_map=32):
    channels = 1 if grayscale else 3
    if name == "LevelNets":
        return LevelNets(channels, feat_map).to(DEVICE), "LevelNets"
    if name == "SideNets":
        return SideNets(channels, feat_map).to(DEVICE), "SideNets"


def make_loader(cfg, train, batch_size):
    cfg["train"] = train
    return create_continual_loaders(cfg=cfg, batch_size=batch_size, shuffle=train)


def get_tasks(experiment, seed):
    if experiment == 1:  # 5MNIST
        datasets_classes = {str(i): i for i in range(10)}
        classes = list(range(10))
        index_to_class = {v: k for k, v in datasets_classes.items()}
        return {
            i + 1: {
                "name": "mnistD",
                "img_size": 28,
                "selected_classes": {index_to_class[idx]: idx for idx in classes[i * 2:(i + 1) * 2]},
                "permute": False,
                "train": True,
                "grayscale": True,
                "feat_map": 32,
                "root": "./",
                "seed": seed,
            }
            for i in range(5)
        }
    if experiment == 2:  # 5 Datasets
        datasets_classes = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
                            "n0": 10, "n1": 11, "n2": 12, "n3": 13, "n4": 14, "n5": 15, "n6": 16, "n7": 17, "n8": 18, "n9": 19,
                            "A": 20, "B": 21, "C": 22, "D": 23, "E": 24, "F": 25, "G": 26, "H": 27, "I": 28, "J": 29,
                            "Tshirt_top": 30, "Trouser": 31, "Pullover": 32, "Dress": 33, "Coat": 34, "Sandal": 35, "Shirt": 36, "Sneaker": 37, "Bag": 38, "Ankle_boot": 39,
                            'airplane': 40, 'automobile': 41, 'bird': 42, 'cat': 43, 'deer': 44, 'dog': 45, 'frog': 46, 'horse': 47, 'ship': 48, 'truck': 49}
        classes = list(range(50))
        index_to_class = {v: k for k, v in datasets_classes.items()}
        grey = [True, True, True, True, True]
        img_sizes = [32, 32, 32, 32, 32]
        return {
            i + 1: {
                "name": "five_data",
                "img_size": img_sizes[i],
                "selected_classes": {index_to_class[idx]: idx for idx in classes[i * 10:(i + 1) * 10]},
                "permute": False,
                "train": True,
                "grayscale": grey[i],
                "feat_map": 32,
                "root": "./",
                "seed": seed,
            }
            for i in range(5)
        }
    if experiment == 3:  # CIFAR-10
        datasets_classes = {'airplane': 0, 'automobile': 1, 'bird': 2, 'cat': 3, 'deer': 4, 'dog': 5, 'frog': 6, 'horse': 7, 'ship': 8, 'truck': 9}
        classes = list(range(10))
        index_to_class = {v: k for k, v in datasets_classes.items()}
        return {
            i + 1: {
                "name": "cifar10",
                "img_size": 32,
                "selected_classes": {index_to_class[idx]: idx for idx in classes[i * 2:(i + 1) * 2]},
                "permute": False,
                "train": True,
                "grayscale": False,
                "feat_map": 32,
                "root": "./",
                "seed": seed,
            }
            for i in range(5)
        }
    if experiment == 4:  # tinyImagenet
        datasets_classes = {str(i): i for i in range(200)}
        classes = list(range(200))
        index_to_class = {v: k for k, v in datasets_classes.items()}
        return {
            i + 1: {
                "name": "tinyImagenet",
                "img_size": 64,
                "selected_classes": {index_to_class[idx]: idx for idx in classes[i * 20:(i + 1) * 20]},
                "permute": False,
                "train": True,
                "grayscale": False,
                "feat_map": 32,
                "root": "./",
                "seed": seed,
            }
            for i in range(10)
        }


def save_model(model, model_name, experiment, task_id, seed):
    # Seed is part of the filename so multiple seeds coexist in one folder
    # and evaluation always loads the checkpoint of the matching seed.
    fname = f"{model_name}_exp{experiment}_seed{seed}_task{task_id}.pth"
    path = CHECKPOINTS / fname
    torch.save(model.state_dict(), path)
    return fname


def load_model_if_exists(model, model_name, experiment, task_id, seed):
    fname = f"{model_name}_exp{experiment}_seed{seed}_task{task_id}.pth"
    path = CHECKPOINTS / fname
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        return True
    return False


def extract_concat_features(model, images):
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        n = len(outputs) // 2
        feats = outputs[n:]
        pooled = []
        for f in feats:
            f = F.adaptive_avg_pool2d(f, (2, 2))
            pooled.append(f.flatten(1))
        return torch.cat(pooled, dim=1)


def remap_labels(labels, class_map):
    return torch.tensor(
        [class_map[int(l.item())] for l in labels],
        device=labels.device
    )


def train_linear_classifier(model, loader, num_classes, device, epochs=30, lr=1e-3, class_map=None):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    x, _ = next(iter(loader))
    x = x.to(device)
    feat_dim = extract_concat_features(model, x).shape[1]
    classifier = nn.Linear(feat_dim, num_classes).to(device)
    optimizer = optim.Adam(classifier.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for ep in range(epochs):
        total_loss = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            if class_map is not None:
                labels = torch.tensor(
                    [class_map[int(l.item())] for l in labels],
                    device=device
                )
            feats = extract_concat_features(model, imgs)
            logits = classifier(feats)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[Linear] Epoch {ep+1}/{epochs} | Loss={total_loss/len(loader):.4f}")
    return classifier


def eval_linear_classifier(model, classifier, loader, device, class_map=None):
    model.eval()
    classifier.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            if class_map is not None:
                labels = torch.tensor(
                    [class_map[int(l.item())] for l in labels],
                    device=device
                )
            feats = extract_concat_features(model, imgs)
            preds = classifier(feats).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


# Continual representation learning for one seed.
def train_representations(args, seed, tasks):
    previous_task_tag = None
    all_ewc_data = []
    print(f"\n ##################  Start of Continual Representaion Learning ")
    model_name = args.encoder
    for task_id in sorted(tasks.keys()):
        print(f"\n ##################  Train Task: {task_id}")
        cfg = tasks[task_id]
        print('data configuation', cfg)
        train_loader = make_loader(cfg, train=True, batch_size=args.batch)
        model, model_name = get_model(args.encoder, cfg.get("grayscale"), cfg.get("feat_map"))
        if previous_task_tag is not None:
            load_path = CHECKPOINTS / f"{model_name}_{previous_task_tag}.pth"
            print(f"Loading previous model: {load_path}")
            model.load_state_dict(torch.load(load_path, map_location=DEVICE))
        current_task_tag = f"exp{args.experiment}_seed{seed}_task{task_id}"
        model_trained = train_autoencoders_independent(
            model=model,
            dataloader=train_loader,
            epochs=args.epochs_rep,
            device=DEVICE,
            all_ewc_data=all_ewc_data,
            ewc_lambda=args.lamb,
            learn_rate=args.lr_rep
        )
        print(f"Computing Fisher for Task {task_id} AFTER training...")
        current_ewc = {}
        for branch_name in [b for b in dir(model_trained) if b.startswith("net") or b.startswith("side")]:
            current_ewc[branch_name] = EWC(getattr(model_trained, branch_name), train_loader, DEVICE)
        current_ewc['task_id'] = task_id
        all_ewc_data.append(current_ewc)
        print(f"Fisher for Task {task_id} stored. Total tasks in memory: {len(all_ewc_data)}")
        save_model(model_trained, model_name, args.experiment, task_id, seed)
        previous_task_tag = current_task_tag
    print("################## End of Continual Representaion Learning \n")


# CIL evaluation for one seed. Returns (per_task_dict, seed_average).
def evaluate_cil(args, seed, tasks):
    print("Evlauation:##################  ")
    print("################## Linear Classifier CIL Evlauation ")
    cil_acc = {}
    model_name = args.encoder
    for task_id in sorted(tasks.keys()):
        print(f"\n--- After Task {task_id} ---")
        model, model_name = get_model(
            args.encoder,
            tasks[task_id]["grayscale"],
            tasks[task_id]["feat_map"]
        )
        # Load the checkpoint for THIS seed and THIS task.
        ckpt = CHECKPOINTS / f"{model_name}_exp{args.experiment}_seed{seed}_task{task_id}.pth"
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        model.to(DEVICE)
        seen_classes = {}
        for t in range(1, task_id + 1):
            seen_classes.update(tasks[t]["selected_classes"])
        cfg_joint = tasks[1].copy()
        cfg_joint["selected_classes"] = seen_classes
        train_loader = make_loader(cfg_joint, train=True, batch_size=args.batch)
        test_loader = make_loader(cfg_joint, train=False, batch_size=args.batch)
        clf = train_linear_classifier(
            model, train_loader,
            num_classes=len(seen_classes),
            device=DEVICE, epochs=args.epochs_cil, lr=args.lr_cil
        )
        acc = eval_linear_classifier(model, clf, test_loader, DEVICE)
        cil_acc[task_id] = acc
        print(f"CIL ACC of task {task_id}: {acc:.2f}%")
    seed_avg = sum(cil_acc.values()) / len(cil_acc)
    for t, a in cil_acc.items():
        print(f"Task {t}: {a:.2f}%")
    print(f"\n ################## Linear Classifier: Average CIL Accuracy (seed {seed}) = {seed_avg:.2f}%")
    return cil_acc, seed_avg


# TIL evaluation for one seed. Returns (per_task_dict, seed_average).
# Uses the FINAL-task checkpoint and evaluates each task with a task-specific
# classifier over that task's classes only (global labels remapped to local 0..K-1).
def evaluate_til(args, seed, tasks):
    print("Evlauation:##################  ")
    print("################## Linear Classifier TIL Evlauation ")
    til_acc = {}
    model_name = args.encoder

    final_task = sorted(tasks.keys())[-1]
    final_cfg = tasks[final_task]
    final_model = get_model(args.encoder, final_cfg.get("grayscale"), final_cfg.get("feat_map"))[0]

    # Load the final-task checkpoint for THIS seed.
    ckpt = CHECKPOINTS / f"{model_name}_exp{args.experiment}_seed{seed}_task{final_task}.pth"
    final_model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    final_model.to(DEVICE)

    for task_id in sorted(tasks.keys()):
        cfg = tasks[task_id]
        print(f"\n Testing final model on Task {task_id}")
        train_loader = make_loader(cfg, train=True, batch_size=args.batch)
        test_loader = make_loader(cfg, train=False, batch_size=args.batch)

        num_classes = len(cfg["selected_classes"])
        # global label -> local index within this task (TIL uses per-task label space)
        global_to_local = {g: i for i, g in enumerate(cfg["selected_classes"].values())}

        clf = train_linear_classifier(
            model=final_model, loader=train_loader,
            num_classes=num_classes, device=DEVICE,
            epochs=args.epochs_til, lr=args.lr_til,
            class_map=global_to_local
        )
        acc = eval_linear_classifier(
            final_model, clf, test_loader, DEVICE,
            class_map=global_to_local
        )
        til_acc[task_id] = acc
        print(f" ################## TIL ACC on task {task_id}: {acc:.2f}%")

    seed_avg = sum(til_acc.values()) / len(til_acc)
    for t, a in til_acc.items():
        print(f"Task {t}: {a:.2f}%")
    print(f"\n ################## Linear Classifier: Average TIL Accuracy (seed {seed}) = {seed_avg:.2f}%")
    return til_acc, seed_avg


def write_results(args, scenario, per_seed):
    json_path = RESULTS / f"{result_stub(args, scenario)}.json"
    seed_avgs = [v["seed_average"] for v in per_seed.values()]
    overall_avg = float(np.mean(seed_avgs))
    overall_std = float(np.std(seed_avgs))
    results = {
        "experiment": args.experiment,
        "encoder": args.encoder,
        "eval": scenario,
        "seeds": args.seeds,
        "epochs_rep": args.epochs_rep,
        "epochs_cil": args.epochs_cil,
        "epochs_til": args.epochs_til,
        "per_seed": per_seed,
        "overall_average": overall_avg,
        "overall_std": overall_std,
    }
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n\n==================== SUMMARY OVER SEEDS ({scenario}) ====================")
    for s, v in per_seed.items():
        print(f"Seed {s}: per-task {v['per_task']} | seed avg {v['seed_average']:.2f}%")
    print(f"Overall {scenario} over {len(seed_avgs)} seeds = {overall_avg:.2f}% +/- {overall_std:.2f}")
    print(f"Results written to: {json_path}")


def main():
    args = parse_args()

    log_path = RESULTS / f"{log_stub(args)}.log"
    # Append so training run and later eval run land in the same log file.
    log_file = open(log_path, "a")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    print("\n" + "=" * 70)
    print(f"RUN START {datetime.now().isoformat()}  |  cmd: {' '.join(sys.argv)}")
    print("=" * 70)

    if args.eval and not (args.CIL or args.TIL):
        print("WARNING: --eval given but both CIL and TIL are disabled; nothing to evaluate.")

    print_config(args)

    cil_per_seed = {}
    til_per_seed = {}

    for seed in args.seeds:
        set_seed(seed)
        print(f"\n==================== SEED {seed} ====================")
        tasks = get_tasks(args.experiment, seed)

        if args.lear_rep:
            train_representations(args, seed, tasks)

        if args.eval and args.CIL:
            per_task, seed_avg = evaluate_cil(args, seed, tasks)
            cil_per_seed[str(seed)] = {
                "per_task": {str(k): v for k, v in per_task.items()},
                "seed_average": seed_avg,
            }

        if args.eval and args.TIL:
            per_task, seed_avg = evaluate_til(args, seed, tasks)
            til_per_seed[str(seed)] = {
                "per_task": {str(k): v for k, v in per_task.items()},
                "seed_average": seed_avg,
            }

    # One JSON per scenario that was evaluated.
    if args.eval and args.CIL and cil_per_seed:
        write_results(args, "CIL", cil_per_seed)
    if args.eval and args.TIL and til_per_seed:
        write_results(args, "TIL", til_per_seed)

    print(f"Log written to: {log_path}")
    log_file.flush()


if __name__ == "__main__":
    main()
