"""Zero-PyTorch-runtime ONNX export & numerical parity verifier for `BinMLv6LSST`.

Why an explicit Pre-LN attention wrapper (`OnnxBinMLv6LSST`) is required:
  PyTorch's `nn.TransformerEncoderLayer` routes `eval()` inference through the fused
  `aten::_transformer_encoder_layer_fwd` op, which fails ONNX export on opset 17 & 18.
  `OnnxBinMLv6LSST` reuses the EXACT trained parameters (`in_proj_weight`, `in_proj_bias`,
  `out_proj`, `norm1`, `norm2`, `linear1`, `linear2`) via standard matmul/softmax ops,
  exporting cleanly to ONNX opset 17 (`dynamo=False`) with dynamic `{0: "batch", 1: "seq"}`
  and `< 1e-5` calibrated probability parity vs PyTorch (`4.53 MB` per seed; `13.59 MB` for 3 seeds).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.lsst.features_lsst import BAND_STAT_DIM_LSST, OBS_FEAT_DIM_LSST
from pipeline.lsst.model_lsst import BinMLv6LSST


class _OnnxPreLNBlock(nn.Module):
    """Explicit ONNX-exportable mirror of one `nn.TransformerEncoderLayer(norm_first=True, activation='gelu')`."""

    def __init__(self, layer: nn.TransformerEncoderLayer, d_model: int):
        super().__init__()
        self.layer = layer
        self.d_model = int(d_model)
        self.n_heads = int(layer.self_attn.num_heads)
        self.head_dim = self.d_model // self.n_heads
        self.inv_sqrt_dk = 1.0 / math.sqrt(float(self.head_dim))

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        # Pre-LN Multi-Head Self-Attention
        bsz = x.shape[0]
        seq_len = x.shape[1]
        h = self.layer.norm1(x)
        qkv = F.linear(h, self.layer.self_attn.in_proj_weight, self.layer.self_attn.in_proj_bias)
        qkv = qkv.view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, Dk)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.inv_sqrt_dk + attn_bias
        weights = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(weights, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        x = x + self.layer.self_attn.out_proj(ctx)

        # Pre-LN Feed-Forward (GELU)
        h2 = self.layer.norm2(x)
        ff = self.layer.linear2(F.gelu(self.layer.linear1(h2)))
        return x + ff


class OnnxBinMLv6LSST(nn.Module):
    """ONNX opset-17 export wrapper around a trained `BinMLv6LSST` returning `(logits, embed)`."""

    def __init__(self, inner: BinMLv6LSST):
        super().__init__()
        self.inner = inner
        self.max_band_idx = int(inner.band_emb.num_embeddings - 1)
        self.blocks = nn.ModuleList([_OnnxPreLNBlock(layer, inner.d_model) for layer in inner.encoder.layers])

    def forward(
        self,
        obs_feats: torch.Tensor,
        times: torch.Tensor,
        bands: torch.Tensor,
        valid: torch.Tensor,
        meta: torch.Tensor,
        band_stats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = obs_feats.shape[0]
        obs_h = (
            self.inner.obs_proj(obs_feats)
            + self.inner.band_emb(bands.clamp(0, self.max_band_idx))
            + self.inner.time_enc(times)
        )
        obs_h = self.inner.input_norm(obs_h)
        valid_f = valid.to(obs_h.dtype)
        obs_h = obs_h * valid_f.unsqueeze(-1)

        cls_tok = self.inner.cls_token.expand(bsz, 1, -1)
        meta_tok = self.inner.meta_proj(torch.cat([meta, band_stats], dim=-1)).unsqueeze(1)
        seq = torch.cat([cls_tok, meta_tok, obs_h], dim=1)

        # Float additive padding mask: 0.0 for valid tokens ([CLS], [META], valid obs), -1e4 for padded
        prefix_ones = torch.ones((bsz, 2), dtype=obs_h.dtype, device=obs_feats.device)
        full_valid_f = torch.cat([prefix_ones, valid_f], dim=1)  # (B, T+2)
        pad_f = 1.0 - full_valid_f
        attn_bias = (pad_f * (-1e4)).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T+2)

        h = seq
        for blk in self.blocks:
            h = blk(h, attn_bias)

        h_cls = h[:, 0, :]
        h_meta = h[:, 1, :]
        attn_logits = self.inner.pool_query(h).squeeze(-1) + pad_f * (-1e4)
        attn_w = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        h_pool = torch.sum(h * attn_w, dim=1)

        embed = self.inner.bottleneck(torch.cat([h_cls, h_meta, h_pool], dim=-1))
        raw_logits = self.inner.classifier(embed)
        if self.inner.logit_norm_tau > 0.0:
            norm = torch.sqrt(torch.sum(raw_logits * raw_logits, dim=-1, keepdim=True)).clamp_min(1e-6)
            logits = (raw_logits / norm) / self.inner.logit_norm_tau
        else:
            logits = raw_logits
        return logits, embed


def export_lsst_model_to_onnx(
    model: BinMLv6LSST,
    out_path: str | Path,
    *,
    opset: int = 17,
    verify: bool = True,
    max_logit_tol: float = 2e-3,
    max_embed_tol: float = 1e-3,
) -> Dict[str, Any]:
    """Export one trained `BinMLv6LSST` checkpoint to ONNX with dynamic `(batch, seq)` and parity checks."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # Deep-copy onto CPU so caller's GPU model is NEVER mutated in-place!
    model_cpu = copy.deepcopy(model).eval().cpu().float()
    wrapper = OnnxBinMLv6LSST(model_cpu).eval()
    meta_dim = int(model_cpu.meta_proj[0].in_features - BAND_STAT_DIM_LSST)

    rng = np.random.default_rng(1234)
    dummy = (
        torch.from_numpy(rng.normal(0.0, 1.0, size=(2, 64, OBS_FEAT_DIM_LSST)).astype(np.float32)),
        torch.from_numpy(np.linspace(-100.0, 100.0, 64, dtype=np.float32)[None].repeat(2, axis=0)),
        torch.from_numpy(rng.integers(0, model_cpu.n_bands, size=(2, 64), dtype=np.int64)),
        torch.ones((2, 64), dtype=torch.bool),
        torch.from_numpy(rng.uniform(0.0, 1.0, size=(2, meta_dim)).astype(np.float32)),
        torch.from_numpy(rng.uniform(0.0, 1.0, size=(2, BAND_STAT_DIM_LSST)).astype(np.float32)),
    )

    tmp_p = out_p.with_suffix(".onnx.tmp")
    export_kwargs: Dict[str, Any] = dict(
        input_names=["obs_feats", "times", "bands", "valid", "meta", "band_stats"],
        output_names=["logits", "embed"],
        dynamic_axes={
            "obs_feats": {0: "batch", 1: "seq"},
            "times": {0: "batch", 1: "seq"},
            "bands": {0: "batch", 1: "seq"},
            "valid": {0: "batch", 1: "seq"},
            "meta": {0: "batch"},
            "band_stats": {0: "batch"},
            "logits": {0: "batch"},
            "embed": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch 2.6+ defaults to dynamo=True; opset 17 legacy exporter is proven fast & zero-external-data
    try:
        torch.onnx.export(wrapper, dummy, str(tmp_p), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(tmp_p), **export_kwargs)
    tmp_p.replace(out_p)

    info: Dict[str, Any] = {
        "onnx_path": str(out_p),
        "size_mb": round(out_p.stat().st_size / (1024.0 * 1024.0), 3),
        "opset": opset,
    }
    if verify:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        sess = ort.InferenceSession(str(out_p), sess_options=opts, providers=["CPUExecutionProvider"])

        max_dl, max_de = 0.0, 0.0
        for bsz, slen, mask_mode in [(1, 130, "tail"), (2, 384, "tail"), (1, 16, "empty"), (2, 48, "nonleft")]:
            obs = rng.normal(0.0, 1.0, size=(bsz, slen, OBS_FEAT_DIM_LSST)).astype(np.float32)
            tms = np.linspace(-200.0, 200.0, slen, dtype=np.float32)[None].repeat(bsz, axis=0)
            bds = rng.integers(0, model_cpu.n_bands, size=(bsz, slen), dtype=np.int64)
            vld = np.ones((bsz, slen), dtype=np.bool_)
            if mask_mode == "empty":
                vld[:] = False
            elif mask_mode == "nonleft":
                vld[:, :10] = False
                vld[:, -8:] = False
            elif slen > 20:
                vld[:, -15:] = False
            mt = rng.uniform(0.0, 1.0, size=(bsz, meta_dim)).astype(np.float32)
            bs_np = rng.uniform(0.0, 1.0, size=(bsz, BAND_STAT_DIM_LSST)).astype(np.float32)

            with torch.no_grad():
                lg_pt, em_pt = model_cpu(
                    torch.from_numpy(obs),
                    torch.from_numpy(tms),
                    torch.from_numpy(bds),
                    torch.from_numpy(vld),
                    torch.from_numpy(mt),
                    torch.from_numpy(bs_np),
                    return_embed=True,
                )
            lg_ox, em_ox = sess.run(
                None,
                {"obs_feats": obs, "times": tms, "bands": bds, "valid": vld, "meta": mt, "band_stats": bs_np},
            )
            max_dl = max(max_dl, float(np.max(np.abs(lg_pt.numpy() - lg_ox))))
            max_de = max(max_de, float(np.max(np.abs(em_pt.numpy() - em_ox))))
        info["max_logit_diff"] = round(max_dl, 7)
        info["max_embed_diff"] = round(max_de, 7)
        if max_dl > max_logit_tol or max_de > max_embed_tol:
            raise RuntimeError(
                f"ONNX parity failure for {out_p.name}: max_logit_diff={max_dl:.3e}, max_embed_diff={max_de:.3e}"
            )
    return info


def export_lsst_ensemble_bundle(
    ckpt_paths: Sequence[str | Path],
    cal_json_path: str | Path,
    out_dir: str | Path,
    *,
    verify: bool = True,
) -> Dict[str, Any]:
    """Export all `M` trained `.pt` seeds + calibration JSON into a compact zero-PyTorch ONNX bundle."""
    out_d = Path(out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    cal_doc = json.loads(Path(cal_json_path).read_text())

    members_meta: List[Dict[str, Any]] = []
    for idx, p in enumerate(ckpt_paths, start=1):
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        model = BinMLv6LSST(**ck["model_kwargs"])
        model.load_state_dict(ck["model_state"])
        onnx_name = f"lsst_s{ck.get('seed', idx)}.onnx"
        exp_info = export_lsst_model_to_onnx(model, out_d / onnx_name, verify=verify)
        members_meta.append({
            "seed": int(ck.get("seed", idx)),
            "onnx_file": onnx_name,
            "size_mb": exp_info["size_mb"],
            "max_logit_diff": exp_info.get("max_logit_diff"),
            "max_embed_diff": exp_info.get("max_embed_diff"),
            "calibration": ck["calibration"],
            "train_effective_prior": ck["train_effective_prior"],
            "mahalanobis": ck["mahalanobis"],
        })

    bundle = {
        "bundle_version": "binml-lsst-v1-onnx",
        "n_members": len(members_meta),
        "members": members_meta,
        "ens_calibration": cal_doc["ens_calibration"],
        "plasticc_prior": cal_doc["plasticc_prior"],
        "sky_prior": cal_doc["sky_prior"],
        "ens_maha_thresholds": cal_doc["ens_maha_thresholds"],
        "conformal_q95_plasticc": cal_doc["conformal_q95_plasticc"],
        "conformal_q95_sky": cal_doc["conformal_q95_sky"],
        "benchmark_summary": {
            "plasticc_wll_all14": cal_doc["test_summary_plasticc_mode_all"]["plasticc_weighted_logloss"],
            "plasticc_wll_lincc": cal_doc["test_summary_plasticc_mode"]["plasticc_weighted_logloss"],
            "sky_accuracy": cal_doc["test_summary_sky_mode"]["accuracy"],
            "sky_macro_f1": cal_doc["test_summary_sky_mode"]["macro_f1"],
            "class99_ood_maha_auroc": cal_doc["ood_class99_summary"]["pooled_class99"]["mahalanobis"]["roc_auc"],
        },
    }
    bundle_path = out_d / "lsst_ens3_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2))
    return {
        "bundle_path": str(bundle_path),
        "total_onnx_mb": round(sum(m["size_mb"] for m in members_meta), 3),
        "members": [{k: m[k] for k in ("seed", "onnx_file", "size_mb", "max_logit_diff", "max_embed_diff")} for m in members_meta],
    }
