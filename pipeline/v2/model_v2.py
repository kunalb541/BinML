"""BinMLv6 — 10-Class Uncertainty-Aware Multi-Band Transformer for Roman GBTDS (v2.2).

Architectural upgrades over BinMLv5 (`pipeline/model.py`):
  1. `IN_CH_V6 = 9`: adds measured-flux SNR (`asinh(z/5)` mean/min/max) and dimensionless
     `intra_chi2`, eliminating white-noise/periodic shortcuts and rescuing 3-15 mmag transits.
     (Static baseline `colours` are intentionally excluded from `BinMLv6` inputs to prevent
     synthetic Planck-SED / field-extinction shortcuts and maximize zero-shot transfer to GULLS
     and real Roman fields; chromatic variability enters through aligned F087/F146/F213 deltas.)
  2. Higher F146 temporal resolution: `1024 bins -> stride 4 -> 256 tokens` (6.75 h/token vs
     16 h/token in v5), capturing sub-day FFPs, narrow transits, and impulsive M-dwarf flares.
  3. **Per-timestep Channel LayerNorm + 4 non-learned extrema carry lanes** in `ConvStemV6`:
     normalizes strictly across channels at each timestep (0.0% cross-time distortion from empty
     post-`t_cut` zero-padding AND 0.0% cross-batch leakage from absent colour bands), while
     masked min/max pooling preserves `dm_min, dm_max, z_min, z_max` losslessly.
  4. **Exact empty-patch attention & pooling masking:** unobserved post-`t_cut` and long-pause
     strided patches (`pooled_obs == 0`) are masked in `attn_mask` and `attn_pool` alongside whole
     absent bands, preventing empty conv-bias tokens from diluting self-attention at early `t_cut`.
  5. **Optional prior-season summary tokens** (`prior_tokens: (B, K, 8)`, `K <= n_prior_tokens`)
     for future Season 2-6 fine-tuning; Season-1 v2.2 checkpoints omit `prior_tokens` cleanly.
  6. **LogitNorm** head option (Wei et al. 2022) preventing overconfident OOD logits.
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
    n_prior_tokens: int = 6     # up to 6 prior GBTDS seasons (unused in Season-1 training)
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


class _ChannelLayerNorm1d(nn.Module):
    """Per-timestep channel LayerNorm for `(B, C, L)` tensors — zero cross-time or cross-batch leakage."""

    def __init__(self, num_channels: int):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class ConvStemV6(nn.Module):
    """Strided conv stem with per-timestep LayerNorm and 4 masked extrema carry lanes.

    Normalizes strictly over channels per timestep (0.0% distortion on early tokens from empty
    post-`t_cut` zero-padding and 0.0% cross-batch leakage from absent bands), masks empty bins
    (`obs_mask == 0`) with `±1e4` sentinels before min/max carry pooling, and returns both
    token embeddings `(B, d_model, L_out)` and patch validity mask `(B, L_out)` when requested.
    """

    def __init__(self, cfg: ModelConfigV6, stride: int):
        super().__init__()
        c = cfg.stem_channels
        conv_c = c - 4
        self.stages = nn.ModuleList()
        in_c, remaining = IN_CH_V6, stride
        while remaining > 1:
            self.stages.append(nn.Sequential(
                nn.Conv1d(in_c, conv_c, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
                _ChannelLayerNorm1d(conv_c),
            ))
            in_c, remaining = c, remaining // 2
        self.out = nn.Conv1d(in_c, cfg.d_model, kernel_size=3, padding=1)

    def forward(
        self, x: torch.Tensor, return_valid: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        obs = (x[:, 4:5] > 0.5).to(x.dtype)
        dm_mn = x[:, CH_DM_MIN:CH_DM_MIN + 1]
        dm_mx = x[:, CH_DM_MAX:CH_DM_MAX + 1]
        z_mn = x[:, CH_Z_MIN:CH_Z_MIN + 1]
        z_mx = x[:, CH_Z_MAX:CH_Z_MAX + 1]
        sent = 1e4
        for stage in self.stages:
            y = stage(x)
            valid = obs > 0.5
            obs = F.max_pool1d(obs, 2)
            pooled_valid = obs > 0.5
            dm_mx = torch.where(pooled_valid, F.max_pool1d(torch.where(valid, dm_mx, -sent), 2), torch.zeros_like(obs))
            dm_mn = torch.where(pooled_valid, -F.max_pool1d(-torch.where(valid, dm_mn, sent), 2), torch.zeros_like(obs))
            z_mx = torch.where(pooled_valid, F.max_pool1d(torch.where(valid, z_mx, -sent), 2), torch.zeros_like(obs))
            z_mn = torch.where(pooled_valid, -F.max_pool1d(-torch.where(valid, z_mn, sent), 2), torch.zeros_like(obs))
            x = torch.cat([y, dm_mn.to(y.dtype), dm_mx.to(y.dtype), z_mn.to(y.dtype), z_mx.to(y.dtype)], dim=1)
        out = self.out(x)
        if return_valid:
            return out, (obs[:, 0] > 0.5)
        return out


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
        feats[b]      : ``(B, L_b, 9)`` float tensor.
        present[b]    : ``(B,)`` bool tensor (True if band observed).
        prior_tokens  : optional ``(B, K, prior_feat_dim)`` with ``K <= n_prior_tokens``.
        prior_mask    : optional ``(B, K)`` bool (True if prior season is present).
        return_pooled : if True, returns ``(logits, pooled)`` where ``pooled`` is ``(B, d_model)``.
        """
        B = feats[self.cfg.bands[0]].shape[0]
        device = feats[self.cfg.bands[0]].device

        toks, keypad = [], []
        for b in self.cfg.bands:
            t_raw, patch_valid = self.stems[b](feats[b].transpose(1, 2), return_valid=True)
            t = t_raw.transpose(1, 2)
            toks.append(t)
            # Mask BOTH completely absent bands AND empty post-t_cut / long-pause strided patches
            band_absent = (~present[b].bool()).unsqueeze(1)
            keypad.append(band_absent | (~patch_valid))

        if prior_tokens is not None and self.cfg.n_prior_tokens > 0:
            n_p = prior_tokens.shape[1]
            if n_p > self.cfg.n_prior_tokens:
                raise ValueError(f"prior_tokens has {n_p} tokens, exceeding cfg.n_prior_tokens={self.cfg.n_prior_tokens}")
            p_tok = self.prior_proj(prior_tokens).to(toks[0].dtype)
            if prior_mask is None:
                p_pad = torch.zeros((B, n_p), device=device, dtype=torch.bool)
            else:
                p_pad = ~prior_mask.bool()
            toks.append(p_tok)
            keypad.append(p_pad)

        h = torch.cat(toks, dim=1)
        h = h + self.pos[:, :h.shape[1], :].to(h.dtype)
        pad = torch.cat(keypad, dim=1)  # True = masked out
        # Guard BEFORE self.blocks so FlashAttention / cuDNN SDPA never sees an all-masked row
        all_masked = pad.all(dim=1, keepdim=True)
        pad = pad & ~all_masked
        attn_mask = (~pad)[:, None, None, :]
        for blk in self.blocks:
            h = blk(h, attn_mask)
        h = self.final_norm(h)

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
