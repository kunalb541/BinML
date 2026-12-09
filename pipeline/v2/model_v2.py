"""BinMLv6 — 10-Class Uncertainty-Aware Multi-Band Transformer for Roman GBTDS (v2).

Architectural upgrades over BinMLv5 (`pipeline/model.py`):
  1. `IN_CH_V6 = 9`: adds measured-flux SNR (`z_mean, z_min, z_max`) and dimensionless
     `intra_chi2`, eliminating the white-noise/periodic shortcut and rescuing 3-15 mmag transits.
  2. Higher F146 temporal resolution: `1024 bins -> stride 4 -> 256 tokens` (6.75 h/token vs
     16 h/token in v5), capturing sub-day FFPs, narrow transits, and impulsive M-dwarf flares.
  3. **4 non-learned extrema carry lanes** in `ConvStemV6`: min-pooled `dm_min`, max-pooled
     `dm_max`, min-pooled `z_min`, and max-pooled `z_max` survive strided convolutions losslessly.
  4. **Optional 6 prior-season summary tokens** (`prior_tokens: (B, 6, 8)`) masked cleanly when
     absent (trained with 50% dropout so one checkpoint handles both Season 1 and Seasons 2-6!).
  5. **LogitNorm** head option (Wei et al. 2022) preventing overconfident OOD logits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.model import EncoderBlock

BAND_BINS_V6: Dict[str, int] = {"F146": 1024, "F087": 96, "F213": 96}
IN_CH_V6: int = 9
# Channel indices: [dm_mean, dm_min, dm_max, frac, obs_mask, z_mean, z_min, z_max, intra_chi2]
CH_DM_MIN, CH_DM_MAX = 1, 2
CH_Z_MIN, CH_Z_MAX = 6, 7


@dataclass
class ModelConfigV6:
    d_model: int = 128
    n_layers: int = 5
    n_heads: int = 4
    dim_ff: int = 384
    dropout: float = 0.1
    n_classes: int = 10
    stem_channels: int = 80
    f146_stride: int = 4        # 1024 -> 256 tokens (6.75 h/token!)
    colour_stride: int = 4      # 96   -> 24 tokens each
    n_prior_tokens: int = 6     # up to 6 prior GBTDS seasons (masked in Season 1)
    prior_feat_dim: int = 8     # per-season summary vector (baseline, rms, skewness, etc.)
    use_logit_norm: bool = True
    logit_norm_tau: float = 0.04
    bands: List[str] = field(default_factory=lambda: ["F146", "F087", "F213"])

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError(f"d_model {self.d_model} not divisible by n_heads {self.n_heads}")
        for name in ("f146_stride", "colour_stride"):
            v = getattr(self, name)
            if v < 1 or (v & (v - 1)):
                raise ValueError(f"{name} must be a power of two, got {v}")
        if self.stem_channels <= 8:
            raise ValueError("stem_channels must exceed the 4 reserved extrema carry lanes")


class ConvStemV6(nn.Module):
    """Strided conv stem with 4 non-learned extrema carry lanes (`dm_min, dm_max, z_min, z_max`)."""

    def __init__(self, cfg: ModelConfigV6, stride: int):
        super().__init__()
        c = cfg.stem_channels
        self.stages = nn.ModuleList()
        in_c, remaining = IN_CH_V6, stride
        while remaining > 1:
            self.stages.append(nn.Sequential(
                nn.Conv1d(in_c, c - 4, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
                nn.BatchNorm1d(c - 4),
            ))
            in_c, remaining = c, remaining // 2
        self.out = nn.Conv1d(in_c, cfg.d_model, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dm_mn = x[:, CH_DM_MIN:CH_DM_MIN + 1]
        dm_mx = x[:, CH_DM_MAX:CH_DM_MAX + 1]
        z_mn = x[:, CH_Z_MIN:CH_Z_MIN + 1]
        z_mx = x[:, CH_Z_MAX:CH_Z_MAX + 1]
        for stage in self.stages:
            y = stage(x)
            dm_mx = F.max_pool1d(dm_mx, 2)
            dm_mn = -F.max_pool1d(-dm_mn, 2)
            z_mx = F.max_pool1d(z_mx, 2)
            z_mn = -F.max_pool1d(-z_mn, 2)
            x = torch.cat([y, dm_mn, dm_mx, z_mn, z_mx], dim=1)
        return self.out(x)


class BinMLv6(nn.Module):
    """10-class uncertainty-aware Roman GBTDS light-curve Transformer."""

    def __init__(self, cfg: Optional[ModelConfigV6] = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfigV6()
        self.stems = nn.ModuleDict({
            b: ConvStemV6(cfg, cfg.f146_stride if b == "F146" else cfg.colour_stride)
            for b in cfg.bands
        })
        self.n_tokens = {
            b: BAND_BINS_V6[b] // (cfg.f146_stride if b == "F146" else cfg.colour_stride)
            for b in cfg.bands
        }
        self.prior_proj = nn.Sequential(
            nn.Linear(cfg.prior_feat_dim, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model),
        )
        total_tok = sum(self.n_tokens.values()) + cfg.n_prior_tokens
        self.pos = nn.Parameter(torch.zeros(1, total_tok, cfg.d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

        self.blocks = nn.ModuleList([
            EncoderBlock(cfg.d_model, cfg.n_heads, cfg.dim_ff, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.attn_pool = nn.Linear(cfg.d_model, 1)
        self.head_norm = nn.LayerNorm(cfg.d_model)
        self.head_drop = nn.Dropout(cfg.dropout)
        self.head_fc = nn.Linear(cfg.d_model, cfg.n_classes)

    def forward(
        self,
        feats: Dict[str, torch.Tensor],
        present: Dict[str, torch.Tensor],
        prior_tokens: Optional[torch.Tensor] = None,
        prior_mask: Optional[torch.Tensor] = None,
        return_pooled: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass.

        Parameters
        ----------
        feats[b]      : ``(B, L_b, 9)`` float32 tensor.
        present[b]    : ``(B,)`` bool tensor (True if band observed).
        prior_tokens  : optional ``(B, n_prior_tokens, prior_feat_dim)`` prior-season summary.
        prior_mask    : optional ``(B, n_prior_tokens)`` bool (True if prior season is present).
        return_pooled : if True, returns ``(logits, pooled)`` where ``pooled`` is ``(B, d_model)``.
        """
        B = feats[self.cfg.bands[0]].shape[0]
        device = feats[self.cfg.bands[0]].device
        dtype = feats[self.cfg.bands[0]].dtype

        toks, keypad = [], []
        for b in self.cfg.bands:
            t = self.stems[b](feats[b].transpose(1, 2)).transpose(1, 2)
            toks.append(t)
            keypad.append((~present[b]).unsqueeze(1).expand(-1, t.shape[1]))

        if prior_tokens is None:
            p_tok = torch.zeros((B, self.cfg.n_prior_tokens, self.cfg.d_model), device=device, dtype=dtype)
            p_pad = torch.ones((B, self.cfg.n_prior_tokens), device=device, dtype=torch.bool)
        else:
            p_tok = self.prior_proj(prior_tokens)
            if prior_mask is None:
                p_pad = torch.zeros((B, self.cfg.n_prior_tokens), device=device, dtype=torch.bool)
            else:
                p_pad = ~prior_mask.bool()
        toks.append(p_tok)
        keypad.append(p_pad)

        h = torch.cat(toks, dim=1) + self.pos
        pad = torch.cat(keypad, dim=1)  # True = masked out
        attn_mask = (~pad)[:, None, None, :]
        for blk in self.blocks:
            h = blk(h, attn_mask)
        h = self.final_norm(h)

        all_masked = pad.all(dim=1, keepdim=True)
        pad = pad & ~all_masked
        w = self.attn_pool(h).squeeze(-1).masked_fill(pad, float("-inf"))
        w = torch.softmax(w, dim=1).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)

        logits = self.head_fc(self.head_drop(self.head_norm(pooled)))
        if return_pooled:
            return logits, pooled
        return logits

    def logit_norm_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """LogitNorm cross-entropy loss (Wei et al. 2022) for superior OOD separation."""
        if self.cfg.use_logit_norm:
            norms = torch.linalg.vector_norm(logits, dim=-1, keepdim=True).clamp(min=1e-6)
            scaled = (logits / norms) / self.cfg.logit_norm_tau
        else:
            scaled = logits
        return F.cross_entropy(scaled, targets, weight=class_weights)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
