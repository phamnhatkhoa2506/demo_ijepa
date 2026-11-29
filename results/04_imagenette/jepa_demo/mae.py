"""Minimal MAE baseline built on the repo's ViT encoder (pixel-space prediction).

Only the training objective differs from I-JEPA: MAE reconstructs normalized pixels of
masked patches with a light decoder, I-JEPA predicts target-encoder representations.
"""
import os
import time
from functools import partial

import torch
import torch.nn as nn

from .common import (CSVLog, build_vit, gpu_random_resized_crop, lr_at, normalize,
                     param_groups)


class MAE(nn.Module):
    def __init__(self, encoder, patch_size=4, dec_dim=128, dec_depth=4, dec_heads=4,
                 mask_ratio=0.75, norm_pix=True):
        super().__init__()
        from src.models.vision_transformer import Block, get_2d_sincos_pos_embed
        self.encoder = encoder
        self.p = patch_size
        self.N = encoder.patch_embed.num_patches
        self.mask_ratio = mask_ratio
        self.norm_pix = norm_pix
        self.dec_embed = nn.Linear(encoder.embed_dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        pe = get_2d_sincos_pos_embed(dec_dim, int(self.N ** .5), cls_token=False)
        self.register_buffer('dec_pos', torch.from_numpy(pe).float().unsqueeze(0))
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.dec_blocks = nn.ModuleList([
            Block(dim=dec_dim, num_heads=dec_heads, mlp_ratio=4., qkv_bias=True, norm_layer=norm)
            for _ in range(dec_depth)])
        self.dec_norm = norm(dec_dim)
        self.dec_pred = nn.Linear(dec_dim, patch_size * patch_size * 3)
        nn.init.normal_(self.mask_token, std=.02)

    def patchify(self, x):
        B, C, H, W = x.shape
        h, p = H // self.p, self.p
        return x.reshape(B, C, h, p, h, p).permute(0, 2, 4, 3, 5, 1).reshape(B, h * h, p * p * C)

    def unpatchify(self, t):
        B, N, _ = t.shape
        h, p = int(N ** .5), self.p
        return t.reshape(B, h, h, p, p, 3).permute(0, 5, 1, 3, 2, 4).reshape(B, 3, h * p, h * p)

    def forward(self, x):
        B = x.size(0)
        ids = torch.rand(B, self.N, device=x.device).argsort(dim=1)
        n_keep = int(self.N * (1 - self.mask_ratio))
        keep, masked = ids[:, :n_keep], ids[:, n_keep:]
        z = self.dec_embed(self.encoder(x, keep))  # encoder sees visible patches only
        full = self.mask_token.expand(B, self.N, -1).clone()
        full = full.scatter(1, keep.unsqueeze(-1).expand(-1, -1, full.size(-1)), z)
        full = full + self.dec_pos
        for blk in self.dec_blocks:
            full = blk(full)
        pred = self.dec_pred(self.dec_norm(full))
        target = self.patchify(x)
        mean, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
        if self.norm_pix:
            target = (target - mean) / (var + 1e-6) ** .5
        mask = torch.zeros(B, self.N, device=x.device).scatter(1, masked, 1.0)
        loss = (((pred - target) ** 2).mean(-1) * mask).sum() / mask.sum()
        return loss, pred, mask, (mean, var)

    @torch.no_grad()
    def reconstruct(self, x):
        """Return (masked input, reconstruction) in normalized image space for visualization."""
        _, pred, mask, (mean, var) = self.forward(x)
        if self.norm_pix:
            pred = pred * (var + 1e-6) ** .5 + mean
        patches = self.patchify(x)
        m = mask.unsqueeze(-1)
        masked_in = self.unpatchify(patches * (1 - m) + patches.min() * m)
        recon = self.unpatchify(patches * (1 - m) + pred * m)
        return masked_in, recon


def train_mae(xtr, device, out_dir, epochs=100, batch_size=256, lr=5e-4, wd=0.05,
              warmup_epochs=10, ckpt_epochs=(50, 100), model_name='vit_tiny', patch_size=4,
              crop_scale=(0.3, 1.0), log_every=50):
    """xtr: uint8 tensor [N,3,32,32] already on `device`."""
    os.makedirs(out_dir, exist_ok=True)
    model = MAE(build_vit(model_name, xtr.size(-1), patch_size), patch_size=patch_size).to(device)
    opt = torch.optim.AdamW(param_groups(model, wd), lr=lr, betas=(0.9, 0.95))
    ipe = xtr.size(0) // batch_size
    total, warm = epochs * ipe, warmup_epochs * ipe
    log = CSVLog(os.path.join(out_dir, 'mae_r0.csv'), ('epoch', 'itr', 'loss'))
    step, t0 = 0, time.time()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(xtr.size(0), device=device)
        model.train()
        for itr in range(ipe):
            for g in opt.param_groups:
                g['lr'] = lr_at(step, total, warm, lr)
            x = gpu_random_resized_crop(normalize(xtr[perm[itr * batch_size:(itr + 1) * batch_size]]),
                                        scale=crop_scale)
            loss = model(x)[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            log.log(ep, itr, f'{loss.item():.5f}')
        print(f'[MAE] epoch {ep}/{epochs} loss {loss.item():.4f} ({time.time() - t0:.0f}s)', flush=True)
        if ep in ckpt_epochs or ep == epochs:
            torch.save({'encoder': model.encoder.state_dict(), 'model': model.state_dict(), 'epoch': ep},
                       os.path.join(out_dir, f'mae-ep{ep}.pth.tar'))
    return model
