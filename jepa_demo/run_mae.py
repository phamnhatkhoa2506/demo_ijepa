"""CLI: train the MAE baseline on one GPU (so several runs can share a machine).

Usage: python jepa_demo/run_mae.py <repo_dir> <data.npz> <out_dir> <gpu> <seed> <epochs> [patch_size=16]
data.npz must contain `xtr`: uint8 [N,H,W,3]. Run it from the directory that holds `jepa_demo/`.
"""
import os
import sys

if __name__ == '__main__':
    repo, npz, out_dir, gpu, seed, epochs = sys.argv[1:7]
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu          # before torch touches CUDA
    sys.path.insert(0, os.path.abspath(repo))
    sys.path.insert(0, os.getcwd())
    import numpy as np
    import torch
    from jepa_demo.common import seed_all, to_gpu_tensor
    from jepa_demo.mae import train_mae

    seed_all(int(seed))
    dev = torch.device('cuda:0')
    xtr = to_gpu_tensor(np.load(npz)['xtr'], dev)
    E = int(epochs)
    patch = int(sys.argv[7]) if len(sys.argv) > 7 else 16
    train_mae(xtr, dev, out_dir, epochs=E, batch_size=128, lr=3e-4, warmup_epochs=10,
              ckpt_epochs=(E // 2, E), model_name='vit_small', patch_size=patch)
