"""Extra analysis of frozen encoders: normalized t-SNE inputs, silhouette, confusion,
per-class accuracy and kNN retrieval figures."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from .common import CIFAR10_CLASSES


def prep_features(f, mode='raw', n_pca=50):
    """f: tensor/ndarray [N,D] -> float64 ndarray.
    mode 'raw': unchanged. 'std_pca': z-score every dim (as the linear probe does), then PCA."""
    f = f.detach().cpu().numpy() if torch.is_tensor(f) else np.asarray(f)
    f = f.astype(np.float64)
    if mode == 'raw':
        return f
    from sklearn.decomposition import PCA
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    return PCA(n_components=min(n_pca, f.shape[1]), random_state=0).fit_transform(f)


def silhouette(f, labels, n=3000, seed=0):
    """Silhouette score of the true classes in feature space (higher = better separated)."""
    from sklearn.metrics import silhouette_score
    labels = np.asarray(labels)
    idx = np.random.default_rng(seed).choice(len(labels), min(n, len(labels)), replace=False)
    return float(silhouette_score(f[idx], labels[idx]))


def linear_probe_preds(ftr, ytr, fte, steps=3000, lr=1e-3, wd=1e-4, bs=1024, seed=0):
    """Same probe as evaluation.linear_probe, but returns test predictions (numpy)."""
    torch.manual_seed(seed)
    mu, sd = ftr.mean(0, keepdim=True), ftr.std(0, keepdim=True) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    clf = nn.Linear(ftr.size(1), int(ytr.max()) + 1).to(ftr.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = ftr.size(0)
    bs = min(bs, n)
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), device=ftr.device)
        loss = F.cross_entropy(clf(ftr[idx]), ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return clf(fte).argmax(1).cpu().numpy()


def per_class_accuracy(preds, y, n_classes=10):
    preds, y = np.asarray(preds), np.asarray(y)
    return np.array([(preds[y == c] == c).mean() for c in range(n_classes)])


def plot_confusions(preds, y, classes=CIFAR10_CLASSES, path=None):
    """preds: dict name -> predicted labels. Row-normalized confusion matrices (percent)."""
    from sklearn.metrics import confusion_matrix
    k = len(preds)
    fig, axes = plt.subplots(1, k, figsize=(5.2 * k, 5.2))
    axes = np.atleast_1d(axes)
    for a, (name, p) in zip(axes, preds.items()):
        cm = confusion_matrix(y, p, normalize='true') * 100
        a.imshow(cm, cmap='Blues', vmin=0, vmax=100)
        for i in range(len(classes)):
            for j in range(len(classes)):
                a.text(j, i, f'{cm[i, j]:.0f}', ha='center', va='center', fontsize=6,
                       color='white' if cm[i, j] > 55 else 'black')
        a.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
        a.set_yticks(range(len(classes)), classes, fontsize=7)
        a.set_xlabel('Dự đoán'); a.set_title(f'{name}\n(acc {np.trace(cm) / len(classes):.1f}%)', fontsize=9)
    axes[0].set_ylabel('Nhãn thật')
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches='tight')
    return fig


def plot_per_class(preds, y, classes=CIFAR10_CLASSES, path=None):
    names = list(preds)
    x = np.arange(len(classes))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for k, n in enumerate(names):
        ax.bar(x + (k - (len(names) - 1) / 2) * w, 100 * per_class_accuracy(preds[n], y, len(classes)), w, label=n)
    ax.set_xticks(x, classes, rotation=30, ha='right'); ax.set_ylabel('Độ chính xác (%)')
    ax.set_title('Độ chính xác linear probe theo từng lớp'); ax.legend(fontsize=8); ax.grid(axis='y', alpha=.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches='tight')
    return fig


@torch.no_grad()
def neighbor_precision(ftr, ytr, fte, yte, k=8, chunk=1000):
    """Fraction of the k nearest train neighbours (cosine) sharing the query's class."""
    ftr, fte = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
    hits = 0.0
    for i in range(0, fte.size(0), chunk):
        idx = (fte[i:i + chunk] @ ftr.T).topk(k, dim=1).indices
        hits += (ytr[idx] == yte[i:i + chunk].unsqueeze(1)).float().mean(1).sum().item()
    return hits / fte.size(0)


@torch.no_grad()
def retrieval_figure(name, ftr, fte, ytr_np, yte_np, xtr_img, xte_img, queries, k=8,
                     classes=CIFAR10_CLASSES, path=None):
    """Each row: query image + its k nearest train images. Green border = same class, red = different."""
    sim = F.normalize(fte[queries], dim=1) @ F.normalize(ftr, dim=1).T
    nn_idx = sim.topk(k, dim=1).indices.cpu().numpy()
    fig, axes = plt.subplots(len(queries), k + 1, figsize=(1.25 * (k + 1), 1.3 * len(queries)))
    for r, q in enumerate(queries):
        axes[r, 0].imshow(xte_img[q], interpolation='nearest')
        axes[r, 0].set_title(classes[yte_np[q]], fontsize=7)
        for c, j in enumerate(nn_idx[r], start=1):
            axes[r, c].imshow(xtr_img[j], interpolation='nearest')
            ok = ytr_np[j] == yte_np[q]
            for s in axes[r, c].spines.values():
                s.set_edgecolor('#2ca02c' if ok else '#d62728'); s.set_linewidth(2.5)
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f'{name} — {k} ảnh gần nhất (xanh = đúng lớp)', fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches='tight')
    return fig
