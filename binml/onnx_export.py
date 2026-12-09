"""ONNX export and lightweight ONNX Runtime backend for BinMLv5.

Allows deploying BinML on low-RAM CPU hosts (e.g., AWS Lightsail $10-$20/mo) using only
``numpy`` + ``onnxruntime`` (~80 MB RSS) instead of installing full PyTorch (~1.5 GB).

Usage (export once on a dev machine with torch + onnx installed):
    python -m binml.onnx_export --weights gapaware --out binml-gapaware.onnx

Runtime (on Lightsail without torch):
    clf = binml.Classifier(weights="binml-gapaware.onnx", backend="onnx")
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from .preprocess import BAND_BINS

_BAND_ORDER: Tuple[str, ...] = ("F146", "F087", "F213")
_DEFAULT_CLASS_NAMES = ["Flat", "PSPL", "NonPSPL", "PeriodicVar", "LongPeriodVar", "Eruptive"]


def build_onnx_wrapper(net, mag_scale: float = 1.0, return_diagnostics: bool = False):
    """Wrap an eval-mode ``BinMLv5`` module into an ONNX-friendly positional-tensor module.

    Replaces ``F.scaled_dot_product_attention`` with explicit matmul + additive float mask
    so export is rock-solid across PyTorch / ONNX Runtime opset versions without boolean-mask
    SDPA quirks. When ``return_diagnostics=True``, returns ``(probs, logits, pooled)`` so
    downstream brokers can compute Logit Energy, Temperature/Prior-Bias calibration, and
    96-D Mahalanobis OOD distance at zero extra forward cost.
    """
    import torch
    import torch.nn as nn

    class OnnxBinMLv5(nn.Module):
        def __init__(self, inner, with_diag: bool):
            super().__init__()
            self.inner = inner
            self.with_diag = bool(with_diag)

        def _block_forward(self, blk, x: torch.Tensor, add_mask: torch.Tensor) -> torch.Tensor:
            B, L, D = x.shape
            y = blk.n1(x)
            qkv = blk.qkv(y).view(B, L, 3, blk.h, blk.dk).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(blk.dk))
            scores = scores + add_mask
            attn = torch.softmax(scores, dim=-1)
            o = torch.matmul(attn, v)
            x = x + blk.proj(o.transpose(1, 2).reshape(B, L, D))
            return x + blk.ff(blk.n2(x))

        def forward(self, f146: torch.Tensor, f087: torch.Tensor, f213: torch.Tensor):
            inputs = {"F146": f146, "F087": f087, "F213": f213}
            toks, keypad = [], []
            for b in self.inner.cfg.bands:
                xb = inputs[b]
                present_b = xb[..., 4].sum(dim=1) > 0
                t = self.inner.stems[b](xb.transpose(1, 2)).transpose(1, 2)
                toks.append(t)
                keypad.append((~present_b).unsqueeze(1).expand(-1, t.shape[1]))
            h = torch.cat(toks, dim=1) + self.inner.pos
            pad = torch.cat(keypad, dim=1)                      # True = masked / absent
            add_mask = pad.to(h.dtype)[:, None, None, :] * (-1e9)
            for blk in self.inner.blocks:
                h = self._block_forward(blk, h, add_mask)
            h = self.inner.final_norm(h)
            all_masked = pad.all(dim=1, keepdim=True)
            eff_pad = pad & ~all_masked
            w = self.inner.attn_pool(h).squeeze(-1)
            w = torch.where(eff_pad, torch.full_like(w, -1e9), w)
            w = torch.softmax(w, dim=1).unsqueeze(-1)
            pooled = (h * w).sum(dim=1)
            logits = self.inner.head(pooled)
            probs = torch.softmax(logits, dim=-1)
            if self.with_diag:
                return probs, logits, pooled
            return probs

    net.eval()
    return OnnxBinMLv5(net, return_diagnostics).eval()


def export_onnx(weights: str = "gapaware", out_path: str = "binml-gapaware.onnx",
                opset: int = 17, include_diagnostics: bool = True) -> str:
    """Export a BinML PyTorch checkpoint to a single self-contained ONNX file."""
    import torch
    from .classifier import _DEFAULT_WEIGHTS, _NAMED_WEIGHTS
    from pipeline.model import BinMLv5, ModelConfigV5

    ckpt_path = _NAMED_WEIGHTS.get(weights, weights) or _DEFAULT_WEIGHTS
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = ModelConfigV5(**{k: v for k, v in ck["config"].items()
                           if k in ModelConfigV5.__dataclass_fields__})
    net = BinMLv5(cfg).to("cpu")
    net.load_state_dict(ck["model"])
    net.eval()
    mag_scale = float(ck.get("mag_scale", 1.0))
    class_names = list(ck.get("class_names", _DEFAULT_CLASS_NAMES))

    wrapper = build_onnx_wrapper(net, mag_scale=mag_scale, return_diagnostics=include_diagnostics)
    dummy = (
        torch.zeros(2, BAND_BINS["F146"], 5, dtype=torch.float32),
        torch.zeros(2, BAND_BINS["F087"], 5, dtype=torch.float32),
        torch.zeros(2, BAND_BINS["F213"], 5, dtype=torch.float32),
    )
    dummy[0][..., 4] = 1.0  # F146 present

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out_names = ["probs", "logits", "pooled"] if include_diagnostics else ["probs"]
    dyn_axes = {
        "f146": {0: "batch"},
        "f087": {0: "batch"},
        "f213": {0: "batch"},
        "probs": {0: "batch"},
    }
    if include_diagnostics:
        dyn_axes["logits"] = {0: "batch"}
        dyn_axes["pooled"] = {0: "batch"}

    export_kwargs = dict(
        input_names=["f146", "f087", "f213"],
        output_names=out_names,
        dynamic_axes=dyn_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    with torch.inference_mode():
        torch.onnx.export(wrapper, dummy, out_path, **export_kwargs)

    # Embed checkpoint metadata (mag_scale & class_names) into ONNX metadata_props
    try:
        import onnx
        model = onnx.load(out_path)
        for k, v in (("mag_scale", repr(mag_scale)), ("class_names", json.dumps(class_names))):
            entry = model.metadata_props.add()
            entry.key = k
            entry.value = v
        onnx.save(model, out_path)
    except ImportError:
        pass
    return os.path.abspath(out_path)


class OnnxForward:
    """Minimal ONNX Runtime inference wrapper (no PyTorch dependency at runtime)."""

    def __init__(self, onnx_path: str, mag_scale: Optional[float] = None,
                 class_names: Optional[List[str]] = None,
                 intra_op_threads: Optional[int] = None):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for backend='onnx'; install with `pip install onnxruntime`"
            ) from exc
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads is not None:
            opts.intra_op_num_threads = int(intra_op_threads)
        self._sess = ort.InferenceSession(onnx_path, sess_options=opts,
                                          providers=["CPUExecutionProvider"])
        self._out_names = [o.name for o in self._sess.get_outputs()]
        meta = self._sess.get_modelmeta().custom_metadata_map or {}
        if mag_scale is None:
            mag_scale = float(meta.get("mag_scale", "1.0"))
        if class_names is None and "class_names" in meta:
            class_names = json.loads(meta["class_names"])
        self.mag_scale = float(mag_scale)
        self.class_names = list(class_names or _DEFAULT_CLASS_NAMES)

    def _build_feeds(self, feats_np: Dict[str, np.ndarray],
                     present_np: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        feeds: Dict[str, np.ndarray] = {}
        for b in _BAND_ORDER:
            x = feats_np[b].astype(np.float32, copy=False)
            fr = present_np[b].astype(np.float32, copy=False)
            obs = np.isfinite(x[:, :, 0]).astype(np.float32)
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            t = np.concatenate([x / self.mag_scale, fr[:, :, None], obs[:, :, None]], axis=2)
            feeds[b.lower()] = np.ascontiguousarray(t, dtype=np.float32)
        return feeds

    def forward_diagnostics(
        self, feats_np: Dict[str, np.ndarray], present_np: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        feeds = self._build_feeds(feats_np, present_np)
        outs = self._sess.run(self._out_names, feeds)
        by_name = dict(zip(self._out_names, outs))
        probs = np.asarray(by_name["probs"], dtype=np.float32)
        logits = np.asarray(by_name["logits"], dtype=np.float32) if "logits" in by_name else None
        pooled = np.asarray(by_name["pooled"], dtype=np.float32) if "pooled" in by_name else None
        return probs, logits, pooled

    def __call__(self, feats_np: Dict[str, np.ndarray],
                 present_np: Dict[str, np.ndarray]) -> np.ndarray:
        probs, _, _ = self.forward_diagnostics(feats_np, present_np)
        return probs


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Export a BinML checkpoint to ONNX for low-RAM CPU deployment.")
    p.add_argument("--weights", default="gapaware", help="Checkpoint name ('gapaware', 'shipped') or .pt path")
    p.add_argument("--out", default="binml-gapaware.onnx", help="Output .onnx path")
    p.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    args = p.parse_args(argv)
    out = export_onnx(weights=args.weights, out_path=args.out, opset=args.opset)
    print(f"Exported ONNX model to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
