"""Frozen-feature evaluation: linear probe (full / low-label) and weighted kNN."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import normalize


@torch.no_grad()
def extract_features(encoder, x_u8, bs=500):
    """Mean-pooled last-layer patch tokens (encoder includes its final LayerNorm)."""
    encoder.eval()
    feats = [encoder(normalize(x_u8[i:i + bs])).mean(1) for i in range(0, x_u8.size(0), bs)]
    return torch.cat(feats)


def balanced_subset(y, frac, seed=0, n_classes=10):
    """Indices of a class-balanced subset with `frac` of the labels."""
    g = np.random.default_rng(seed)
    y = np.asarray(y)
    per = max(1, int(round(frac * len(y) / n_classes)))
    return np.concatenate([g.choice(np.where(y == c)[0], min(per, (y == c).sum()), replace=False)
                           for c in range(n_classes)])


def linear_probe(ftr, ytr, fte, yte, steps=3000, lr=1e-3, wd=1e-4, bs=1024, seed=0):
    """Train a linear classifier on standardized frozen features; return test accuracy."""
    torch.manual_seed(seed)
    mu, sd = ftr.mean(0, keepdim=True), ftr.std(0, keepdim=True) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    clf = nn.Linear(ftr.size(1), int(ytr.max()) + 1).to(ftr.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n, bs = ftr.size(0), min(bs, ftr.size(0))
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), device=ftr.device)
        loss = F.cross_entropy(clf(ftr[idx]), ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return (clf(fte).argmax(1) == yte).float().mean().item()


@torch.no_grad()
def knn_accuracy(ftr, ytr, fte, yte, k=20, T=0.07, n_classes=10, chunk=1000):
    """Cosine-similarity kNN with temperature-weighted votes (as in DINO/InstDisc)."""
    ftr, fte = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
    k = min(k, ftr.size(0))
    correct = 0
    for i in range(0, fte.size(0), chunk):
        sim, idx = (fte[i:i + chunk] @ ftr.T).topk(k, dim=1)
        votes = torch.zeros(sim.size(0), n_classes, device=ftr.device)
        votes.scatter_add_(1, ytr[idx], (sim / T).exp())
        correct += (votes.argmax(1) == yte[i:i + chunk]).sum().item()
    return correct / fte.size(0)


def evaluate_encoder(encoder, xtr, ytr, xte, yte, fracs=(1.0, 0.1, 0.01), probe_steps=3000):
    """Full evaluation suite for one frozen encoder. Returns (results dict, test features)."""
    ftr, fte = extract_features(encoder, xtr), extract_features(encoder, xte)
    res = {'knn': knn_accuracy(ftr, ytr, fte, yte),
           'feat_std': ftr.std(0).mean().item()}  # ~0 would signal representation collapse
    for frac in fracs:
        idx = torch.as_tensor(balanced_subset(ytr.cpu().numpy(), frac), device=ftr.device)
        res[f'linear_{frac:g}'] = linear_probe(ftr[idx], ytr[idx], fte, yte, steps=probe_steps)
    return res, fte
