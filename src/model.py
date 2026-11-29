"""Fusion Transformer (midterm Sec. 3.5 'Fusion'); with only the box group it is the box-only baseline B1.

1. each cue group g -> its own 2-layer MLP -> e_g (same size for every group)
2. token z_t = W [e_box, e_scene, ...]           (one token per sample)
3. + learned positional encoding -> 2-layer Transformer encoder (d=64, 4 heads) -> mean-pool -> linear -> logit
Modality dropout: during training every group is independently replaced by zeros with prob p
(at least one group is always kept). The same zero-masking switches a cue off at test time.
"""
import torch
import torch.nn as nn


class FusionTransformer(nn.Module):
    def __init__(self, group_dims, seq_len=10, d=64, emb=32, heads=4, layers=2, ff=128, dropout=0.1, p_modal=0.15):
        super().__init__()
        self.names = list(group_dims)
        self.enc = nn.ModuleDict({g: nn.Sequential(nn.Linear(k, emb), nn.ReLU(), nn.Linear(emb, emb))
                                  for g, k in group_dims.items()})
        self.proj = nn.Linear(emb * len(self.names), d)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, 1)
        self.p_modal = p_modal if len(self.names) > 1 else 0.0

    def forward(self, xs, off=()):
        """xs: dict group -> (B, L, k). off: groups to switch off (zeroed embedding input)."""
        B = next(iter(xs.values())).shape[0]
        keep = torch.ones(B, len(self.names), device=self.pos.device)
        if self.training and self.p_modal > 0:
            keep = (torch.rand(B, len(self.names), device=keep.device) > self.p_modal).float()
            none = keep.sum(1) == 0
            if none.any():  # never drop every cue: restore one at random
                keep[none, torch.randint(len(self.names), (int(none.sum()),), device=keep.device)] = 1
        es = []
        for i, g in enumerate(self.names):
            x = xs[g] * keep[:, i].view(B, 1, 1)
            if g in off:
                x = torch.zeros_like(x)
            es.append(self.enc[g](x))
        z = self.proj(torch.cat(es, -1)) + self.pos
        return self.head(self.tr(z).mean(1)).squeeze(-1)
