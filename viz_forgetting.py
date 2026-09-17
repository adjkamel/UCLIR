
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from models import LevelNets, SideNets
from dataloader import create_continual_loaders
from main import get_tasks  

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUT = Path("viz")
OUT.mkdir(exist_ok=True)

EXP_NAMES = {1: "5-Splits MNIST", 3: "5-Splits CIFAR-10", 4: "10-Splits Tiny ImageNet"}
SUPPORTED_EXPERIMENTS = [1, 3, 4]
N_EXAMPLES = 4


DEFAULTS = {
    1: {"source_task": 1, "eval_tasks": [1, 2, 3, 4, 5]},
    3: {"source_task": 1, "eval_tasks": [1, 2, 3, 4, 5]},
    4: {"source_task": 3, "eval_tasks": [3, 5, 7, 10]},
}

DPI = 300
IMG_INTERP = "bicubic"     
HEATMAP_INTERP = "nearest"  




def get_branches(model):
    return sorted(n for n in dir(model) if n.startswith("net") or n.startswith("side"))


def denorm(img, mean=0.1307, std=0.3081):
    return img * std + mean


def to_disp(t, grayscale):
    t = t.detach().cpu().float()
    if grayscale:
        t = denorm(t).clamp(0, 1)
        return t[0].numpy()
    t = t.clamp(0, 1)
    return t.permute(1, 2, 0).numpy()


def build_model(grayscale, feat_map, encoder):
    ch = 1 if grayscale else 3
    m = LevelNets(ch, feat_map) if encoder == "LevelNets" else SideNets(ch, feat_map)
    return m.to(DEVICE)


def load_ckpt(encoder, grayscale, feat_map, ckpt_path):
    model = build_model(grayscale, feat_map, encoder)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    return model


def sample_diverse_images(cfg, n_examples=N_EXAMPLES, pool_batch=256):

    loader = create_continual_loaders(dict(cfg, train=False), batch_size=pool_batch, shuffle=True)
    imgs, labels = next(iter(loader))
    labels = torch.as_tensor([int(l) for l in labels])
    unique_classes = sorted(set(labels.tolist()))

    chosen_idx, chosen_labels = [], []
    for c in unique_classes[:n_examples]:
        idx = (labels == c).nonzero(as_tuple=True)[0][0].item()
        chosen_idx.append(idx)
        chosen_labels.append(c)

    ptr = 0
    while len(chosen_idx) < n_examples:
        c = unique_classes[ptr % len(unique_classes)]
        idxs = (labels == c).nonzero(as_tuple=True)[0].tolist()
        pick = next((i for i in idxs if i not in chosen_idx), idxs[0])
        chosen_idx.append(pick)
        chosen_labels.append(c)
        ptr += 1

    return imgs[chosen_idx].to(DEVICE), chosen_labels




def combined_heatmap_grid(images, labels, level_models, side_models, eval_tasks,
                           grayscale, tag, exp_name):
    n_examples = images.size(0)
    n_tasks = len(eval_tasks)

    level_names = get_branches(level_models[0])
    side_names = get_branches(side_models[0])
    row_labels = [("LevelNets", n) for n in level_names] + [("SideNets", n) for n in side_names]
    n_rows = len(row_labels)


    amaps = {rl: [[None] * n_tasks for _ in range(n_examples)] for rl in row_labels}

    for t_idx in range(n_tasks):
        with torch.no_grad():
            lout = level_models[t_idx](images)
            sout = side_models[t_idx](images)
        lfeat = lout[len(level_names):]
        sfeat = sout[len(side_names):]
        for bi, name in enumerate(level_names):
            a = lfeat[bi].mean(1).detach().cpu().numpy()  # [B,h,w]
            for e in range(n_examples):
                amaps[("LevelNets", name)][e][t_idx] = a[e]
        for bi, name in enumerate(side_names):
            a = sfeat[bi].mean(1).detach().cpu().numpy()
            for e in range(n_examples):
                amaps[("SideNets", name)][e][t_idx] = a[e]

    n_cols = n_examples * (n_tasks + 1)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.15 * n_cols, 1.15 * n_rows))

    for ri, rl in enumerate(row_labels):
        group, name = rl
        row_label_text = f"{group}\n{name}"
        for e in range(n_examples):
            block0 = e * (n_tasks + 1)
            # reference-image column: only draw the image once, on row 0
            ax_ref = axes[ri, block0]
            if ri == 0:
                ax_ref.imshow(to_disp(images[e], grayscale),
                              cmap="gray" if grayscale else None, interpolation=IMG_INTERP)
                ax_ref.set_title(f"Example {e + 1}\n(class {labels[e]})", fontsize=8)
            ax_ref.set_xticks([]); ax_ref.set_yticks([])
            if ri != 0:
                ax_ref.axis("off")
            # heatmap columns
            for c, t in enumerate(eval_tasks):
                ax = axes[ri, block0 + 1 + c]
                ax.imshow(amaps[rl][e][c], cmap="jet", interpolation=HEATMAP_INTERP)
                ax.set_xticks([]); ax.set_yticks([])
                if ri == 0:
                    ax.set_title(f"task {t}", fontsize=8)
        axes[ri, 0].set_ylabel(row_label_text, fontsize=8, rotation=0,
                               ha="right", va="center", labelpad=28)

    fig.suptitle(f"Activation-map preservation across tasks (native resolution) -- {exp_name}",
                 fontsize=13)
    fig.tight_layout()
    out_path = OUT / f"heatmap_grid_{tag}.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path




def combined_retention_curve(images, level_models, side_models, eval_tasks, tag, exp_name):
    level_names = get_branches(level_models[0])
    side_names = get_branches(side_models[0])
    row_labels = [("LevelNets", n) for n in level_names] + [("SideNets", n) for n in side_names]

    pooled_by_task = []  # per task: {row_label: [n_examples, D]}
    for t_idx in range(len(eval_tasks)):
        with torch.no_grad():
            lout = level_models[t_idx](images)
            sout = side_models[t_idx](images)
        lfeat = lout[len(level_names):]
        sfeat = sout[len(side_names):]
        pooled = {}
        for bi, name in enumerate(level_names):
            pooled[("LevelNets", name)] = F.adaptive_avg_pool2d(lfeat[bi], (4, 4)).flatten(1).cpu()
        for bi, name in enumerate(side_names):
            pooled[("SideNets", name)] = F.adaptive_avg_pool2d(sfeat[bi], (4, 4)).flatten(1).cpu()
        pooled_by_task.append(pooled)

    ref = pooled_by_task[0]
    colors = plt.cm.tab10(np.linspace(0, 1, len(row_labels)))


    all_sims = {}
    global_min = 1.0
    for rl in row_labels:
        sims = []
        for t_idx in range(len(eval_tasks)):
            sim = F.cosine_similarity(pooled_by_task[t_idx][rl], ref[rl], dim=1).mean().item()
            sims.append(sim)
        all_sims[rl] = sims
        global_min = min(global_min, min(sims))


    margin = 0.05
    y_bottom = max(0.0, np.floor((global_min - margin) * 20) / 20)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, rl in enumerate(row_labels):
        group, name = rl
        sims = all_sims[rl]
        ls = "-" if group == "LevelNets" else "--"
        marker = "o" if group == "LevelNets" else "s"
        ax.plot(eval_tasks, sims, color=colors[i], linestyle=ls, marker=marker,
                linewidth=2, markersize=6, label=f"{group}: {name}")

    ax.set_xlabel("Task checkpoint")
    ax.set_ylabel("Retention (cosine similarity to source-task state)")
    ax.set_title(f"Feature retention across tasks -- {exp_name}", fontsize=13)
    ax.set_xticks(eval_tasks)
    ax.set_ylim(y_bottom, 1.02)  # zoom into the range this experiment actually spans
    ax.grid(alpha=0.3)
    # legend fully outside the axes so it never overlaps the curves
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, borderaxespad=0)
    fig.tight_layout()
    out_path = OUT / f"retention_curve_{tag}.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path




def main_viz():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", type=int, required=True, choices=SUPPORTED_EXPERIMENTS,
                    help="1=5-Splits MNIST, 3=5-Splits CIFAR-10, 4=10-Splits Tiny ImageNet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source_task", type=int, default=None,
                    help="defaults: exp1/3 -> 1, exp4 -> 3")
    ap.add_argument("--eval_tasks", type=int, nargs="+", default=None,
                    help="defaults: exp1/3 -> 1 2 3 4 5, exp4 -> 3 5 7 10")
    ap.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = ap.parse_args()

    d = DEFAULTS[args.experiment]
    source_task = args.source_task if args.source_task is not None else d["source_task"]
    eval_tasks = args.eval_tasks if args.eval_tasks is not None else d["eval_tasks"]

    tasks = get_tasks(args.experiment, args.seed)
    if source_task not in tasks:
        raise ValueError(f"source_task {source_task} not in {sorted(tasks.keys())} "
                          f"for experiment {args.experiment}")
    cfg = dict(tasks[source_task])

    exp_name = EXP_NAMES[args.experiment]
    tag = f"exp{args.experiment}_seed{args.seed}"
    print(f"[{exp_name}] source_task={source_task}, eval_tasks={eval_tasks}, "
          f"dataset folder='{cfg['name']}', grayscale={cfg['grayscale']}")

    images, labels = sample_diverse_images(cfg, N_EXAMPLES)
    print(f"Sampled {N_EXAMPLES} examples with classes: {labels}")

    level_models, side_models = [], []
    for t in eval_tasks:
        lp = Path(args.ckpt_dir) / f"LevelNets_exp{args.experiment}_seed{args.seed}_task{t}.pth"
        sp = Path(args.ckpt_dir) / f"SideNets_exp{args.experiment}_seed{args.seed}_task{t}.pth"
        if not lp.exists():
            raise FileNotFoundError(f"Missing checkpoint: {lp}")
        if not sp.exists():
            raise FileNotFoundError(f"Missing checkpoint: {sp}")
        level_models.append(load_ckpt("LevelNets", cfg["grayscale"], cfg.get("feat_map", 32), lp))
        side_models.append(load_ckpt("SideNets", cfg["grayscale"], cfg.get("feat_map", 32), sp))

    p1 = combined_heatmap_grid(images, labels, level_models, side_models, eval_tasks,
                                cfg["grayscale"], tag, exp_name)
    p2 = combined_retention_curve(images, level_models, side_models, eval_tasks, tag, exp_name)

    print(f"Saved:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main_viz()