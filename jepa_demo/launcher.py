"""Single-process launcher for the *unmodified* official I-JEPA training loop.

Why: the repo's main.py hardcodes NCCL + MASTER_PORT 40112, so two runs on the same
machine collide on the port. Here we pin one GPU, start a 1-process gloo group (so the
repo's init_distributed() returns early) and call src.train.main directly.

Usage: python launcher.py <repo_dir> <config.yaml> [gpu_index] [seed]

The repo's train.py fixes torch/numpy seed 0 at import time; the optional `seed` re-seeds right
after that import (before main() builds the model), so different seeds give different init and
augmentation/mask positions. The sampler's shuffling order stays the repo's fixed one.
"""
import os
import sys
from pathlib import Path

import yaml

if __name__ == '__main__':
    repo, cfg = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    if len(sys.argv) > 3:                       # must be set before torch touches CUDA
        os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[3]
    os.environ.setdefault('USE_LIBUV', '0')     # Windows torch builds lack libuv TCPStore
    import torch.distributed as dist
    store = Path(cfg).with_name('gloo_store')
    if store.exists():
        store.unlink()
    dist.init_process_group('gloo', init_method=store.as_uri(), rank=0, world_size=1)
    sys.path.insert(0, repo)
    os.chdir(repo)
    from src.train import main
    if len(sys.argv) > 4:
        import numpy as np
        import torch
        torch.manual_seed(int(sys.argv[4]))
        np.random.seed(int(sys.argv[4]))
    with open(cfg, encoding='utf-8') as f:
        main(args=yaml.safe_load(f))
    dist.destroy_process_group()
