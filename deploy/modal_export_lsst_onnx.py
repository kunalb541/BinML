"""Export trained 3-seed BinML-LSST checkpoints on Modal Volume to a compact zero-PyTorch ONNX bundle."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("rubin-binml-lsst-export-v1")
vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=True)

export_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3",
        "numpy>=1.26",
        "scipy>=1.12",
        "onnx>=1.16",
        "onnxruntime>=1.18",
    )
    .add_local_dir(str(REPO_ROOT / "pipeline"), remote_path="/root/repo/pipeline")
)


@app.function(image=export_image, cpu=4, memory=16384, volumes={"/vol": vol}, timeout=900)
def export_lsst_onnx_bundle_on_vol(
    ckpt_paths: List[str],
    cal_json_path: str,
    export_subdir: str = "exports/lsst_v1_ens3_onnx",
) -> Dict[str, Any]:
    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.onnx_export import export_lsst_ensemble_bundle

    out_dir = Path("/vol") / export_subdir
    res = export_lsst_ensemble_bundle(ckpt_paths, cal_json_path, out_dir, verify=True)
    vol.commit()
    print("[LSST ONNX Export] DONE ->", json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def main(
    ckpts: str = "/vol/checkpoints/lsst_v1_s1/binml_lsst_v1_s1.pt,/vol/checkpoints/lsst_v1_s2/binml_lsst_v1_s2.pt,/vol/checkpoints/lsst_v1_s3/binml_lsst_v1_s3.pt",
    cal_json: str = "/vol/checkpoints/lsst_ens_cal/binml_lsst_v1_s1_binml_lsst_v1_s2_binml_lsst_v1_s3_cal.json",
    export_subdir: str = "exports/lsst_v1_ens3_onnx",
):
    ckpt_list = [c.strip() for c in ckpts.split(",") if c.strip()]
    res = export_lsst_onnx_bundle_on_vol.remote(ckpt_list, cal_json, export_subdir=export_subdir)
    print(json.dumps(res, indent=2))
