"""Shared helpers: data loading, GPU augmentation, LR schedule, repo model builders.

Models always come from the official I-JEPA repo (`src.models.vision_transformer`),
so I-JEPA, MAE and the supervised baseline share the exact same ViT backbone.
"""
import csv
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)  # same normalization as the repo's make_transforms
STD = (0.229, 0.224, 0.225)
CIFAR10_CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck')


def add_repo(repo_dir):
    repo_dir = os.path.abspath(repo_dir)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    return repo_dir


def seed_all(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- data
def load_cifar10(root, smoke=False, n_train=512, n_test=256):
    """Return uint8 arrays x[N,32,32,3] and int64 labels y[N] for train and test."""
    if smoke:  # synthetic stand-in so the pipeline can be tested offline on CPU
        g = np.random.default_rng(0)
        ytr = g.integers(0, 10, n_train)
        yte = g.integers(0, 10, n_test)
        xtr = g.integers(0, 256, (n_train, 32, 32, 3), dtype=np.uint8)
        xte = g.integers(0, 256, (n_test, 32, 32, 3), dtype=np.uint8)
        return xtr, ytr.astype(np.int64), xte, yte.astype(np.int64)
    import torchvision
    tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
    te = torchvision.datasets.CIFAR10(root, train=False, download=True)
    return (tr.data, np.array(tr.targets, dtype=np.int64),
            te.data, np.array(te.targets, dtype=np.int64))


def export_imagefolder(x, y, out_dir, classes=CIFAR10_CLASSES):
    """Write images as out_dir/<class>/<idx>.png so the repo's ImageFolder loader can read them."""
    from PIL import Image
    for c in classes:
        os.makedirs(os.path.join(out_dir, c), exist_ok=True)
    for i, (img, lab) in enumerate(zip(x, y)):
        p = os.path.join(out_dir, classes[lab], f'{i:05d}.png')
        if not os.path.exists(p):
            Image.fromarray(img).save(p)
    return out_dir


def to_gpu_tensor(x_u8, device):
    """uint8 [N,H,W,C] numpy -> uint8 [N,C,H,W] tensor kept on device."""
    return torch.from_numpy(x_u8).permute(0, 3, 1, 2).contiguous().to(device)


def normalize(x_u8):
    x = x_u8.float().div_(255.)
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def denormalize(x):
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def gpu_random_resized_crop(x, scale=(0.3, 1.0), ratio=(3 / 4, 4 / 3), flip=True):
    """Batched RandomResizedCrop + horizontal flip on GPU via affine grids (x: [B,C,H,W])."""
    B, dev = x.size(0), x.device
    area = torch.empty(B, device=dev).uniform_(*scale)
    r = torch.exp(torch.empty(B, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1])))
    w = torch.sqrt(area * r).clamp(max=1.0)
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
    sx = w * torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0) if flip else w
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2] = sx, cx
    theta[:, 1, 1], theta[:, 1, 2] = h, cy
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)


# --------------------------------------------------------------------------- optim
def lr_at(step, total, warmup, base_lr, start_lr=0.0, final_lr=1e-6):
    if step < warmup:
        return start_lr + (base_lr - start_lr) * step / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return final_lr + (base_lr - final_lr) * 0.5 * (1 + math.cos(math.pi * t))


def param_groups(model, wd):
    """No weight decay on biases / norm params (same rule as the repo's init_opt)."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if (n.endswith('bias') or p.ndim == 1) else decay).append(p)
    return [{'params': decay, 'weight_decay': wd}, {'params': no_decay, 'weight_decay': 0.0}]


class CSVLog:
    def __init__(self, path, header):
        self.path = path
        with open(path, 'w', newline='') as f:
            csv.writer(f).writerow(header)

    def log(self, *row):
        with open(self.path, 'a', newline='') as f:
            csv.writer(f).writerow(row)


# --------------------------------------------------------------------------- models
def build_vit(model_name='vit_tiny', img_size=32, patch_size=4):
    import src.models.vision_transformer as vit
    return vit.__dict__[model_name](img_size=[img_size], patch_size=patch_size)


def load_ijepa_encoder(ckpt_path, model_name='vit_tiny', img_size=32, patch_size=4, key='target_encoder'):
    """Load the (EMA) target encoder from a checkpoint written by the repo's train.py."""
    enc = build_vit(model_name, img_size, patch_size)
    sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = {k.replace('module.', '', 1): v for k, v in sd[key].items()}
    enc.load_state_dict(state)
    return enc, sd.get('epoch')
