"""Supervised-from-scratch baseline: same repo ViT + linear head on mean-pooled tokens."""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import build_vit, gpu_random_resized_crop, lr_at, normalize, param_groups


class ViTClassifier(nn.Module):
    def __init__(self, encoder, n_classes=10):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.embed_dim, n_classes)

    def forward(self, x):
        return self.head(self.encoder(x).mean(1))


@torch.no_grad()
def accuracy(model, x_u8, y, bs=1000):
    model.eval()
    correct = 0
    for i in range(0, x_u8.size(0), bs):
        correct += (model(normalize(x_u8[i:i + bs])).argmax(1) == y[i:i + bs]).sum().item()
    return correct / x_u8.size(0)


def train_supervised(xtr, ytr, xte, yte, device, steps, batch_size=256, lr=1e-3, wd=0.05,
                     warmup_frac=0.05, label_smoothing=0.1, model_name='vit_tiny', patch_size=4,
                     tag='sup', print_every=1000):
    """xtr/xte: uint8 tensors [N,3,H,W] on device; ytr/yte: int64 tensors on device."""
    model = ViTClassifier(build_vit(model_name, xtr.size(-1), patch_size)).to(device)
    opt = torch.optim.AdamW(param_groups(model, wd), lr=lr)
    warm, t0, n = int(warmup_frac * steps), time.time(), xtr.size(0)
    bs = min(batch_size, n)
    for step in range(steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(step, steps, warm, lr)
        idx = torch.randint(0, n, (bs,), device=device)
        x = gpu_random_resized_crop(normalize(xtr[idx]), scale=(0.5, 1.0))
        model.train()
        loss = F.cross_entropy(model(x), ytr[idx], label_smoothing=label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % print_every == 0 or step + 1 == steps:
            print(f'[{tag}] step {step + 1}/{steps} loss {loss.item():.3f} '
                  f'test-acc {accuracy(model, xte, yte):.4f} ({time.time() - t0:.0f}s)', flush=True)
    return model, accuracy(model, xte, yte)
