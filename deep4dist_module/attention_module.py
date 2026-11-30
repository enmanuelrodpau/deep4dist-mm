
import torch
import torch.nn as nn
import os
import numpy as np
#GCA module adapted from https://github.com/changzy00/pytorch-attention/blob/master/attention_mechanisms/gate_channel_module.py


class GatedChannelAttention(nn.Module):
    def __init__(
        self,
        num_channels,
        epsilon=1e-5,
        mode='l2',
        after_relu=False,
        spatial=False,
        
    ):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.beta  = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.epsilon = epsilon
        self.mode = mode
        self.after_relu = after_relu
        self.spatial = spatial


    def forward(self, x, epoch=None, step=None):
        if self.spatial:
            if self.mode == 'l2':
                embedding = torch.sqrt(x.pow(2) + self.epsilon) * self.alpha
                denom = torch.sqrt(embedding.pow(2).mean(dim=1, keepdim=True) + self.epsilon)
                norm = self.gamma / denom
            elif self.mode == 'l1':
                _x = x if self.after_relu else torch.abs(x)
                embedding = _x * self.alpha
                denom = torch.abs(embedding).mean(dim=1, keepdim=True) + self.epsilon
                norm = self.gamma / denom
            else:
                raise ValueError("Unknown mode")
        else:
            if self.mode == 'l2':
                embedding = (x.pow(2).sum((2,3), keepdim=True) + self.epsilon).pow(0.5) * self.alpha
                norm = self.gamma / (embedding.pow(2).mean(dim=1, keepdim=True) + self.epsilon).pow(0.5)
            elif self.mode == 'l1':
                _x = x if self.after_relu else torch.abs(x)
                embedding = _x.sum((2,3), keepdim=True) * self.alpha
                norm = self.gamma / (torch.abs(embedding).mean(dim=1, keepdim=True) + self.epsilon)
            else:
                raise ValueError("Unknown mode")

        gate = 1. + torch.tanh(embedding * norm + self.beta)

        return x * gate




class TemporalAttention(nn.Module):
    def __init__(self, d_in, d_hidden=64, temperature=1.0):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.Tanh(),
            nn.Linear(d_hidden, 1, bias=False),
        )
        self.temperature = temperature

    def forward(self, x, t_mask=None, return_weights=False):
        """
        x:      (B, H, W, T, D)
        t_mask: (B, T), True/1 == padded
        """
        B, H, W, T, D = x.shape
        logits = self.score(x).squeeze(-1) / self.temperature     # (B, H, W, T)

        if t_mask is not None:
            mask = t_mask.bool()[:, None, None, :]                # (B,1,1,T)
        else:
            mask = torch.zeros(B, 1, 1, T, dtype=torch.bool, device=x.device)

        # Stable softmax, then zero out masked steps and renormalize over valid ones
        logits = logits - logits.max(dim=3, keepdim=True).values
        alpha = torch.softmax(logits, dim=3)                      # (B, H, W, T)
        alpha = alpha.masked_fill(mask, 0.0)
        Z = alpha.sum(dim=3, keepdim=True).clamp_min(1e-8)
        alpha = alpha / Z                                          # only valid steps sum to 1

        # Context (padded x are zeros, so they don't contribute anyway)
        ctx = (alpha[..., None] * x).sum(dim=3)                   # (B, H, W, D)

        if return_weights:
            return ctx, alpha
        return ctx, None