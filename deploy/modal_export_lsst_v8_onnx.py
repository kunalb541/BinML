#!/usr/bin/env python3
"""Export verified opset-17 ONNX models for BinML-LSST v8-Hard21 (21 classes: 20 ELAsTiCC + Class 20 Flat/Undetectable)."""
import json
import sys
from pathlib import Path

import modal
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("rubin-binml-lsst-v8-export")
vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=False)

v8_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.3", "numpy>=1.26", "scipy>=1.12", "onnx>=1.16", "onnxruntime>=1.18")
    .add_local_dir(str(REPO_ROOT / "pipeline"), remote_path="/root/repo/pipeline")
    .add_local_dir(str(REPO_ROOT / "binml"), remote_path="/root/repo/binml")
)


@app.function(image=v8_image, cpu=4, memory=8192, timeout=300, volumes={"/vol": vol})
def export_v8_onnx():
    import onnxruntime as ort
    import torch
    import torch.nn as nn

    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.model_lsst import BinMLv6LSST
    from pipeline.lsst.onnx_export import OnnxBinMLv6LSST

    vol.reload()
    out_dir = Path("/vol/exports/lsst_v8_hard21")
    out_dir.mkdir(parents=True, exist_ok=True)

    class OnnxBinMLv6LSSTHard21(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = OnnxBinMLv6LSST(backbone)
            self.undet_head = nn.Sequential(
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 1),
            )

        def forward(self, obs, tms, bds, vld, mt, bs):
            lg20, emb = self.backbone(obs, tms, bds, vld, mt, bs)
            lg_flat = self.undet_head(emb)
            return torch.cat([lg20, lg_flat], dim=1), emb

    exported = []
    for seed in (1, 2, 3):
        ck = torch.load(f"/vol/checkpoints/lsst_v8_hard21_s{seed}/best_v8_hard21_s{seed}.pt", map_location="cpu", weights_only=False)
        bb = BinMLv6LSST(**ck["model_kwargs"]).eval()
        # Load backbone + undet_head weights cleanly
        bb_state = {k[len("backbone."):]: v for k, v in ck["best_state"].items() if k.startswith("backbone.")}
        uh_state = {k[len("undet_head."):]: v for k, v in ck["best_state"].items() if k.startswith("undet_head.")}
        bb.load_state_dict(bb_state)
        m = OnnxBinMLv6LSSTHard21(bb).eval()
        m.undet_head.load_state_dict(uh_state)

        dummy = (
            torch.zeros(2, 64, 9, dtype=torch.float32),
            torch.zeros(2, 64, dtype=torch.float32),
            torch.zeros(2, 64, dtype=torch.long),
            torch.ones(2, 64, dtype=torch.bool),
            torch.zeros(2, 15, dtype=torch.float32),
            torch.zeros(2, 30, dtype=torch.float32),
        )
        onnx_path = out_dir / f"lsst_v8_hard21_s{seed}.onnx"
        torch.onnx.export(
            m,
            dummy,
            str(onnx_path),
            input_names=["obs_feats", "times", "bands", "valid", "meta", "band_stats"],
            output_names=["logits21", "embed"],
            dynamic_axes={
                "obs_feats": {0: "batch", 1: "seq"},
                "times": {0: "batch", 1: "seq"},
                "bands": {0: "batch", 1: "seq"},
                "valid": {0: "batch", 1: "seq"},
                "meta": {0: "batch"},
                "band_stats": {0: "batch"},
                "logits21": {0: "batch"},
                "embed": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
        # Verify dynamic shapes (B=1,L=16), (B=1,L=130), (B=2,L=384) exact parity vs PyTorch!
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        max_diff = 0.0
        for bsz, slen in ((1, 16), (1, 130), (2, 384)):
            inp = (
                torch.randn(bsz, slen, 9),
                torch.linspace(0, 100, slen)[None].repeat(bsz, 1),
                torch.randint(0, 6, (bsz, slen)),
                torch.ones(bsz, slen, dtype=torch.bool),
                torch.randn(bsz, 15),
                torch.randn(bsz, 30),
            )
            with torch.no_grad():
                pt_lg, _ = m(*inp)
            ort_lg, _ = sess.run(None, {
                "obs_feats": inp[0].numpy(), "times": inp[1].numpy(), "bands": inp[2].numpy(),
                "valid": inp[3].numpy(), "meta": inp[4].numpy(), "band_stats": inp[5].numpy(),
            })
            max_diff = max(max_diff, float(np.max(np.abs(pt_lg.numpy() - ort_lg))))
        assert max_diff < 1e-3, f"Dynamic ONNX parity failed: {max_diff}"
        sz_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
        print(f"Exported {onnx_path.name}: {sz_mb} MB | dynamic max_logit_diff={max_diff:.2e}", flush=True)
        exported.append({"file": onnx_path.name, "size_mb": sz_mb, "max_diff": max_diff})

    vol.commit()
    return exported


@app.local_entrypoint()
def main():
    res = export_v8_onnx.remote()
    print(json.dumps(res, indent=2))
