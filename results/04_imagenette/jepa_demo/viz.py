"""Figures for the demo: masks, loss curves, accuracy bars, t-SNE, MAE reconstructions."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from .common import CIFAR10_CLASSES, denormalize

TARGET_COLORS = ['#e6194b', '#f58231', '#ffe119', '#3cb44b', '#911eb4', '#46f0f0']


def _grid_mask(indices, grid):
    m = np.zeros(grid * grid, dtype=bool)
    m[np.asarray(indices).reshape(-1)] = True
    return m.reshape(grid, grid)


def plot_masks(collator, images, grid=8, path=None):
    """Sample masks with the repo's MaskCollator and overlay them on real images."""
    n = len(images)
    _, masks_enc, masks_pred = collator([(torch.zeros(1), 0) for _ in range(n)])
    up = images.shape[1] // grid
    fig, axes = plt.subplots(n, 3, figsize=(7.5, 2.6 * n))
    axes = np.atleast_2d(axes)
    for i in range(n):
        img = images[i].astype(float) / 255.
        ctx = np.kron(_grid_mask(masks_enc[0][i].numpy(), grid), np.ones((up, up)))
        axes[i, 0].imshow(img, interpolation='nearest')
        axes[i, 1].imshow(img * (0.25 + 0.75 * ctx[..., None]), interpolation='nearest')
        axes[i, 2].imshow(img * 0.35, interpolation='nearest')
        for j, mp in enumerate(masks_pred):
            tm = np.kron(_grid_mask(mp[i].numpy(), grid), np.ones((up, up)))
            rgba = np.zeros(tm.shape + (4,))
            rgba[..., :3] = plt.matplotlib.colors.to_rgb(TARGET_COLORS[j % len(TARGET_COLORS)])
            rgba[..., 3] = tm * 0.55
            axes[i, 2].imshow(rgba, interpolation='nearest')
        for a in axes[i]:
            a.set_xticks([]); a.set_yticks([])
    for a, t in zip(axes[0], ['Ảnh gốc', 'Context (encoder nhìn thấy)', f'{len(masks_pred)} target blocks']):
        a.set_title(t, fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches='tight')
    return fig


def epoch_loss(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    return df.groupby('epoch')['loss'].mean()


def plot_losses(curves, path=None):
    """curves: dict name -> (csv_path, ylabel). One panel per curve (scales differ)."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 3.6))
    axes = np.atleast_1d(axes)
    for a, (name, (p, ylab)) in zip(axes, curves.items()):
        s = epoch_loss(p)
        a.plot(s.index, s.values, lw=2)
        a.set_title(name); a.set_xlabel('epoch'); a.set_ylabel(ylab); a.grid(alpha=.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches='tight')
    return fig


def plot_accuracy_bars(table, cols, labels, path=None, title=''):
    """table: dict model -> dict metric -> acc. Grouped bars, one group per metric."""
    models = list(table)
    x = np.arange(len(cols))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(1.9 * len(cols) + 3, 4))
    for k, m in enumerate(models):
        vals = [100 * table[m].get(c, np.nan) for c in cols]
        bars = ax.bar(x + (k - (len(models) - 1) / 2) * w, vals, w, label=m)
        ax.bar_label(bars, fmt='%.1f', fontsize=7, padding=1)
    ax.set_xticks(x, labels); ax.set_ylabel('Test accuracy (%)'); ax.set_title(title)
    ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0)); ax.grid(axis='y', alpha=.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches='tight')
    return fig


def plot_tsne(feats, labels, n=3000, path=None, seed=0, classes=CIFAR10_CLASSES):
    """feats: dict name -> tensor [N,D] (test set). Same random subset for every panel."""
    from sklearn.manifold import TSNE
    labels = np.asarray(labels)
    idx = np.random.default_rng(seed).choice(len(labels), min(n, len(labels)), replace=False)
    fig, axes = plt.subplots(1, len(feats), figsize=(4.2 * len(feats), 4.2))
    axes = np.atleast_1d(axes)
    for a, (name, f) in zip(axes, feats.items()):
        f = f[idx].cpu().numpy() if torch.is_tensor(f) else f[idx]
        emb = TSNE(n_components=2, perplexity=min(30, len(idx) // 4), init='pca', random_state=seed).fit_transform(f)
        a.scatter(emb[:, 0], emb[:, 1], c=labels[idx], cmap='tab10', s=3, vmin=0, vmax=9)
        a.set_title(name); a.set_xticks([]); a.set_yticks([])
    handles = [plt.Line2D([], [], marker='o', ls='', color=plt.cm.tab10(i / 9), label=c)
               for i, c in enumerate(classes)]
    fig.legend(handles=handles, loc='lower center', ncol=min(10, len(classes)), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if path:
        fig.savefig(path, dpi=130, bbox_inches='tight')
    return fig


def plot_mae_recon(x, masked_in, recon, path=None, n=6):
    rows = [('Ảnh gốc', x), ('Input MAE (75% bị che)', masked_in), ('MAE tái tạo pixel', recon)]
    fig, axes = plt.subplots(3, n, figsize=(1.6 * n, 5))
    for r, (t, imgs) in enumerate(rows):
        imgs = denormalize(imgs[:n]).permute(0, 2, 3, 1).cpu().numpy()
        for c in range(n):
            axes[r, c].imshow(imgs[c], interpolation='nearest'); axes[r, c].axis('off')
        axes[r, 0].set_title(t, fontsize=9, loc='left')
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130, bbox_inches='tight')
    return fig
