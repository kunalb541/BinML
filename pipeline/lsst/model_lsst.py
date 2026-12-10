"""BinMLv6LSST: Continuous-time 6-band (`ugrizy`) Transformer for Vera C. Rubin / LSST alerts.

Architectural highlights:
  - **Continuous Multi-Scale Fourier Time Encoding (`float32` phase-exact):** Log-spaced periods
    from `0.05 d` (1.2 hr: M-dwarf flares, RRL) to `1,500 d` (4.1 yr: Mira, AGN, SLSN, PISN)
    with learnable frequency & phase refinement so irregular LSST cadences (`WFD` and `DDF`)
    require zero information-losing grid quantization.
  - **6-Band Native Tokenization (`u, g, r, i, z, y`):** Learned passband embeddings +
    uncertainty-aware 9-channel signed DIA flux tokens (preserving all ~43–44% negative fluxes).
  - **Contextual `[META]` Token + `[CLS]` Token:** Pre-LN Transformer Encoder lets every
    photometric observation cross-attend directly with `hostgal_photoz`, `mwebv`, `ddf_bool`,
    Galactic latitude `sin(b)`, and causal per-band summary stats (solving rest-frame time
    dilation `(1 + z)` and absolute luminosity implicitly).
  - **128-D Mahalanobis Bottleneck + fp32 LogitNorm Head (`tau = 0.04`):** Drop-in compatible
    with `pipeline/v2/calibrate.py` (`fit_temperature_and_bias`, `fit_mahalanobis_ood`,
    `fit_mondrian_conformal`) and 3-seed epistemic JSD for unseen Class-99 (`991..994`) OOD.
  - **Leakage-Free On-GPU Causal Prefix Augmentation:** Randomly truncates training curves to
    `horizon_days ~ LogUniform(2, 180)` AND recomputes shape-normalized flux (`ch1`) and all `30`
    per-band summary stats strictly from visible prefix observations!
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from pipeline.lsst.classes_lsst import N_BANDS_LSST, N_CLASSES_LSST
from pipeline.lsst.features_lsst import BAND_STAT_DIM_LSST, GLOBAL_FLUX_SCALE, META_DIM_LSST, OBS_FEAT_DIM_LSST


class ContinuousFourierTimeEncoding(nn.Module):
    """Multi-scale continuous Fourier encoding over irregular timestamps `t_rel` (in days)."""

    def __init__(
        self,
        d_model: int,
        n_freqs: int = 32,
        min_period_d: float = 0.05,
        max_period_d: float = 1500.0,
    ):
        super().__init__()
        periods = torch.logspace(math.log10(min_period_d), math.log10(max_period_d), n_freqs)
        init_log_omega = torch.log((2.0 * math.pi) / periods)
        self.log_omega = nn.Parameter(init_log_omega)
        self.phase = nn.Parameter(torch.zeros(n_freqs))
        self.proj = nn.Linear(2 * n_freqs, d_model)

    def forward(self, times_days: torch.Tensor) -> torch.Tensor:
        t_f32 = times_days.float().unsqueeze(-1)
        omega = torch.exp(self.log_omega.float()).view(1, 1, -1)
        ang = t_f32 * omega + self.phase.float().view(1, 1, -1)
        feats = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.proj(feats.to(self.proj.weight.dtype))


class BinMLv6LSST(nn.Module):
    """Continuous-time 6-band Rubin/LSST classifier with 128-D OOD bottleneck & fp32 LogitNorm head."""

    def __init__(
        self,
        n_classes: int = N_CLASSES_LSST,
        obs_dim: int = OBS_FEAT_DIM_LSST,
        meta_dim: int = META_DIM_LSST,
        band_stat_dim: int = BAND_STAT_DIM_LSST,
        n_bands: int = N_BANDS_LSST,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 5,
        ff_mult: int = 4,
        dropout: float = 0.12,
        n_time_freqs: int = 32,
        embed_dim: int = 128,
        logit_norm_tau: float = 0.04,
    ):
        super().__init__()
        self.n_classes = int(n_classes)
        self.n_bands = int(n_bands)
        self.d_model = int(d_model)
        self.embed_dim = int(embed_dim)
        self.logit_norm_tau = float(logit_norm_tau)

        self.obs_proj = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.band_emb = nn.Embedding(n_bands, d_model)
        self.time_enc = ContinuousFourierTimeEncoding(d_model=d_model, n_freqs=n_time_freqs)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_drop = nn.Dropout(dropout)

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.meta_proj = nn.Sequential(
            nn.Linear(meta_dim + band_stat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.pool_query = nn.Linear(d_model, 1)

        self.bottleneck = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.classifier = nn.Linear(embed_dim, n_classes)

    def forward(
        self,
        obs_feats: torch.Tensor,
        times: torch.Tensor,
        bands: torch.Tensor,
        valid: torch.Tensor,
        meta: torch.Tensor,
        band_stats: torch.Tensor,
        return_embed: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        bsz = obs_feats.shape[0]
        max_b = self.band_emb.num_embeddings - 1
        obs_h = self.obs_proj(obs_feats) + self.band_emb(bands.long().clamp(0, max_b)) + self.time_enc(times)
        obs_h = self.input_drop(self.input_norm(obs_h))
        obs_h = obs_h * valid.unsqueeze(-1).to(obs_h.dtype)

        cls_tok = self.cls_token.expand(bsz, 1, -1)
        meta_in = torch.cat([meta, band_stats], dim=-1)
        meta_tok = self.meta_proj(meta_in).unsqueeze(1)

        seq = torch.cat([cls_tok, meta_tok, obs_h], dim=1)
        prefix_valid = torch.ones((bsz, 2), dtype=torch.bool, device=valid.device)
        full_valid = torch.cat([prefix_valid, valid.bool()], dim=1)
        pad_mask = ~full_valid

        h = self.encoder(seq, src_key_padding_mask=pad_mask)
        h_cls = h[:, 0, :]
        h_meta = h[:, 1, :]

        attn_logits = self.pool_query(h).squeeze(-1)
        attn_logits = attn_logits.masked_fill(pad_mask, -1e4)
        attn_w = torch.softmax(attn_logits.float(), dim=-1).to(h.dtype).unsqueeze(-1)
        h_pool = torch.sum(h * attn_w, dim=1)

        embed = self.bottleneck(torch.cat([h_cls, h_meta, h_pool], dim=-1))
        raw_logits = self.classifier(embed).float()
        # Keep LogitNorm output strictly in float32 (avoids bf16 0.125 step quantization at ||z||_2 = 25!)
        if self.logit_norm_tau > 0.0:
            norm = torch.linalg.vector_norm(raw_logits, ord=2, dim=-1, keepdim=True).clamp_min(1e-6)
            logits = (raw_logits / norm) / self.logit_norm_tau
        else:
            logits = raw_logits

        if return_embed:
            return logits, embed.float()
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _masked_linear_quantile(vals: torch.Tensor, mask: torch.Tensor, q: float) -> torch.Tensor:
    """Zero-sync vectorized masked quantile along dim=1 matching `np.percentile(..., method='linear')`."""
    cnt = mask.sum(dim=1)  # (K,)
    sorted_v, _ = torch.sort(vals.masked_fill(~mask, float("inf")), dim=1)
    pos = float(q) * (cnt.clamp(min=1).float() - 1.0)
    lo = pos.floor().long()
    hi = pos.ceil().long()
    frac = pos - lo.float()
    v_lo = sorted_v.gather(1, lo.unsqueeze(1)).squeeze(1)
    v_hi = sorted_v.gather(1, hi.unsqueeze(1)).squeeze(1)
    out = v_lo + frac * (v_hi - v_lo)
    return torch.where(cnt > 0, out, torch.ones_like(out))


def _recompute_causal_scale_and_band_stats_gpu(
    obs_feats: torch.Tensor,
    times: torch.Tensor,
    bands: torch.Tensor,
    valid: torch.Tensor,
    row_mask: torch.Tensor,
    n_bands: int = N_BANDS_LSST,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Zero-sync vectorized recomputation of `ch1`, `ch5` (`dt_any`), `ch6` (`dt_same`), `ch7` (`slope`), & `band_stats`.

    Recovers exact flux `f = 10 * sinh(ch0)` and error `fe = expm1(5 * ch3)` in float32 (clamp [-20, 20]
    so bright Galactic flares up to 2.4e9 FLUXCAL never clip) strictly over visible tokens (`valid == True`).
    """
    idx = torch.nonzero(row_mask, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return obs_feats, None
    sub_obs = obs_feats[idx].float()  # (K, L, 9)
    sub_t = times[idx].float()        # (K, L)
    sub_b = bands[idx].long()         # (K, L)
    sub_v = valid[idx].bool()         # (K, L)
    k_cnt, seq_len = sub_v.shape
    device = obs_feats.device

    ch0 = sub_obs[:, :, 0]
    ch2 = sub_obs[:, :, 2]  # asinh((f/fe)/3)
    ch3 = sub_obs[:, :, 3]  # log1p(fe)/5
    f_vis = GLOBAL_FLUX_SCALE * torch.sinh(ch0.clamp(-20.0, 20.0))
    fe_vis = torch.expm1((5.0 * ch3).clamp(0.0, 20.0)).clamp_min(1e-4)

    # 1. Vectorized causal per-object scale & ch1 (ZERO Python row loop, ZERO CUDA syncs!)
    p95 = _masked_linear_quantile(f_vis.abs(), sub_v, 0.95)
    med_e = _masked_linear_quantile(fe_vis, sub_v, 0.50)
    scale = torch.clamp(torch.maximum(p95, med_e), min=1.0).unsqueeze(1)
    new_ch1 = torch.where(sub_v, torch.asinh(f_vis / scale), torch.zeros_like(ch0))

    # 2. Vectorized causal dt_any (`ch5`) across visible tokens
    pos_idx = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(k_cnt, seq_len)
    neg_one = torch.full((k_cnt, 1), -1, device=device, dtype=torch.long)
    vis_idx = torch.where(sub_v, pos_idx, torch.full_like(pos_idx, -1))
    prev_any = torch.cummax(torch.cat([neg_one, vis_idx[:, :-1]], dim=1), dim=1).values
    has_prev_any = sub_v & (prev_any >= 0)
    dt_any = torch.where(
        has_prev_any,
        (sub_t - sub_t.gather(1, prev_any.clamp(min=0))).clamp(min=0.0),
        torch.zeros_like(sub_t),
    )
    new_ch5 = torch.log1p(dt_any) / 5.0

    # 3. Vectorized per-band summary stats + exact `ch6` (`dt_same`) & `ch7` (`slope_same`)
    new_bstats = torch.zeros((k_cnt, n_bands, 5), dtype=torch.float32, device=device)
    new_ch6 = torch.zeros_like(ch0)
    new_ch7 = torch.zeros_like(ch0)
    zeros_k = torch.zeros((k_cnt,), dtype=torch.float32, device=device)
    for bi in range(n_bands):
        mb = sub_v & (sub_b == bi)
        cnt = mb.sum(dim=1)
        has_b = cnt > 0
        new_bstats[:, bi, 0] = has_b.float()
        new_bstats[:, bi, 1] = torch.where(has_b, torch.log1p(cnt.float()) / 5.0, zeros_k)
        c0_max = ch0.masked_fill(~mb, -1e9).max(dim=1).values
        c0_min = ch0.masked_fill(~mb, 1e9).min(dim=1).values
        c2_max = ch2.abs().masked_fill(~mb, -1e9).max(dim=1).values
        new_bstats[:, bi, 2] = torch.where(has_b, c0_max, zeros_k)
        new_bstats[:, bi, 3] = torch.where(has_b, c0_min, zeros_k)
        new_bstats[:, bi, 4] = torch.where(has_b, c2_max, zeros_k)

        # Same-band dt & slope strictly over remaining visible tokens in band `bi`
        b_idx = torch.where(mb, pos_idx, torch.full_like(pos_idx, -1))
        prev_b = torch.cummax(torch.cat([neg_one, b_idx[:, :-1]], dim=1), dim=1).values
        has_pb = mb & (prev_b >= 0)
        pb_safe = prev_b.clamp(min=0)
        dt_b = (sub_t - sub_t.gather(1, pb_safe)).clamp(min=0.0)
        df_b = f_vis - f_vis.gather(1, pb_safe)
        fe_pair = torch.hypot(fe_vis, fe_vis.gather(1, pb_safe)).clamp_min(1e-6)
        slope_b = torch.asinh(df_b / (fe_pair * dt_b.clamp_min(0.05)))
        new_ch6 = torch.where(has_pb, torch.log1p(dt_b) / 5.0, new_ch6)
        new_ch7 = torch.where(has_pb, slope_b, new_ch7)

    obs_out = obs_feats.clone()
    obs_out[idx, :, 1] = new_ch1.to(obs_feats.dtype)
    obs_out[idx, :, 5] = new_ch5.to(obs_feats.dtype)
    obs_out[idx, :, 6] = new_ch6.to(obs_feats.dtype)
    obs_out[idx, :, 7] = new_ch7.to(obs_feats.dtype)
    return obs_out, new_bstats.view(k_cnt, -1)


def apply_lsst_train_augmentations(
    obs_feats: torch.Tensor,
    times: torch.Tensor,
    bands: torch.Tensor,
    valid: torch.Tensor,
    meta: torch.Tensor,
    band_stats: torch.Tensor,
    *,
    causal_prefix_prob: float = 0.35,
    min_horizon_days: float = 2.0,
    max_horizon_days: float = 180.0,
    photoz_drop_prob: float = 0.15,
    meta_context_drop_prob: float = 0.10,
    band_drop_prob: float = 0.12,
    obs_drop_prob: float = 0.05,
    time_jitter_days: float = 0.02,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """On-GPU batch augmentations for LSST robustness: causal prefix truncation, photo-z/meta/band/obs dropout.

    Recomputes `ch1`, `ch5` (`dt_any`), `ch6` (`dt_same`), `ch7` (`slope_same`), and all `30` `band_stats`
    strictly on visible tokens whenever prefix truncation, band dropout, or observation dropout modifies `valid`.
    """
    device = obs_feats.device
    bsz, seq_len = valid.shape
    obs_out = obs_feats.clone()
    times_out = times.clone()
    valid_out = valid.clone()
    meta_out = meta.clone()
    bstat_out = band_stats.clone()
    recompute_mask = torch.zeros((bsz,), dtype=torch.bool, device=device)

    # 1. Leakage-free causal prefix truncation augmentation (`horizon ~ LogUniform(min, max)`)
    if causal_prefix_prob > 0.0:
        do_trunc = torch.rand((bsz,), device=device, generator=generator) < causal_prefix_prob
        if do_trunc.any():
            u_h = torch.rand((bsz,), device=device, generator=generator)
            log_lo, log_hi = math.log(min_horizon_days), math.log(max_horizon_days)
            horizons = torch.exp(log_lo + u_h * (log_hi - log_lo))
            cand = valid_out & (times_out <= horizons.unsqueeze(1))
            safe = do_trunc & (cand.sum(dim=1) >= 3)
            if safe.any():
                valid_out = torch.where(safe.unsqueeze(1), cand, valid_out)
                recompute_mask |= safe

    # 2. Photo-z dropout (zero out is_gal, photoz, photoz_err, has_photoz -> cols 0..3)
    if photoz_drop_prob > 0.0:
        drop_pz = torch.rand((bsz,), device=device, generator=generator) < photoz_drop_prob
        if drop_pz.any():
            meta_out[drop_pz, :4] = 0.0

    # 2b. Sky-context metadata dropout (mwebv, ddf, sin_b, |sin_b|, photoz_err -> robustness for partial alerts)
    if meta_context_drop_prob > 0.0:
        drop_ctx = torch.rand((bsz,), device=device, generator=generator) < meta_context_drop_prob
        if drop_ctx.any():
            meta_out[drop_ctx, 2] = 0.0
            meta_out[drop_ctx, 4:8] = 0.0

    # 3. Random single-band dropout (zero matching observations & recompute causal stats)
    if band_drop_prob > 0.0:
        do_bdrop = torch.rand((bsz,), device=device, generator=generator) < band_drop_prob
        if do_bdrop.any():
            drop_b = torch.randint(0, N_BANDS_LSST, (bsz,), device=device, generator=generator)
            match = do_bdrop.unsqueeze(1) & (bands.long() == drop_b.unsqueeze(1))
            rem_cnt = (valid_out & ~match).sum(dim=1)
            safe = rem_cnt >= 3
            eff_match = match & safe.unsqueeze(1)
            valid_out = valid_out & ~eff_match
            eff_bdrop = do_bdrop & safe & eff_match.any(dim=1)
            recompute_mask |= eff_bdrop

    # 4. Mild random observation dropout (cloudy nights) — also triggers exact causal recomputation
    if obs_drop_prob > 0.0:
        keep_obs = torch.rand((bsz, seq_len), device=device, generator=generator) >= obs_drop_prob
        cand_valid = valid_out & keep_obs
        safe_obs = cand_valid.sum(dim=1) >= 3
        changed_obs = safe_obs & (cand_valid != valid_out).any(dim=1)
        valid_out = torch.where(safe_obs.unsqueeze(1), cand_valid, valid_out)
        recompute_mask |= changed_obs

    # Recompute `ch1`, `ch5`, `ch6`, `ch7`, & `band_stats` strictly on visible tokens (ZERO syncs)
    if recompute_mask.any():
        obs_out, new_bs = _recompute_causal_scale_and_band_stats_gpu(
            obs_out, times_out, bands, valid_out, recompute_mask
        )
        if new_bs is not None:
            bstat_out[recompute_mask] = new_bs.to(bstat_out.dtype)

    # 5. Tiny timestamp jitter
    if time_jitter_days > 0.0:
        jitter = (torch.rand((bsz, seq_len), device=device, generator=generator) * 2.0 - 1.0) * time_jitter_days
        times_out = times_out + jitter * valid_out.to(times_out.dtype)

    obs_out = obs_out * valid_out.unsqueeze(-1).to(obs_out.dtype)
    return obs_out, times_out, bands, valid_out, meta_out, bstat_out
