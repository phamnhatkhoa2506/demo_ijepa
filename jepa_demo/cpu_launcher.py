"""CPU-only launcher for SMOKE tests of the official I-JEPA training loop.

The repo's main.py hardcodes NCCL/CUDA. Here we start a single-process gloo group first,
so the repo's init_distributed() returns early, then call the *unmodified* src.train.main.
Usage: python cpu_launcher.py <repo_dir> <config.yaml>
"""
import os
import sys

import yaml

if __name__ == '__main__':
    repo, cfg = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    os.environ.setdefault('USE_LIBUV', '0')  # Windows torch builds lack libuv TCPStore
    import torch
    import torch.distributed as dist
    store = os.path.join(os.path.dirname(cfg), 'gloo_store')
    if os.path.exists(store):
        os.remove(store)
    dist.init_process_group('gloo', init_method='file:///' + store.replace('\\', '/'),
                            rank=0, world_size=1)
    sys.path.insert(0, repo)
    os.chdir(repo)
    from src.train import main
    with open(cfg) as f:
        main(args=yaml.safe_load(f))
    dist.destroy_process_group()
