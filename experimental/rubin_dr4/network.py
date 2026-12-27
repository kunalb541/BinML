"""Rebuild the live network as trainable PyTorch from its exported ONNX weights.

The original checkpoints live on a cloud volume. The export keeps every weight, but the legacy exporter
renames and transposes the matrices of layers applied to sequences, so they are matched by graph node.
Needs the `onnx` package (development only).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pipeline.lsst.model_lsst_v2 import build_binml_lsst_v2

# Metadata fields that depend on which broker sent the alert or on the catalogue that supplied the label.
HOST_FIELDS = (0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14)
LONGITUDE = (6, 7)


def rebuild(path: str | Path):
    """Trainable copy of one exported ensemble member."""
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(path)).graph
    weights = {t.name: numpy_helper.to_array(t).copy() for t in graph.initializer}
    state = {k[len("inner."):]: v for k, v in weights.items() if k.startswith("inner.")}
    for node in graph.node:
        used = [i for i in node.input if i in weights and not i.startswith("inner.")]
        if node.op_type == "MatMul" and used:
            layer = node.name.strip("/").split("/")[:-1]
            if layer[0].startswith("blocks."):
                k = layer[0].split(".")[1]
                name = f"encoder.layers.{k}." + {1: "self_attn.in_proj_weight"}.get(len(layer), "")
                if len(layer) > 1:
                    name += ("self_attn.out_proj" if layer[1] == "out_proj" else layer[1]) + ".weight"
            else:
                name = {"obs_proj.0": "obs_proj.0", "obs_proj.3": "obs_proj.3", "proj": "time_enc.proj",
                        "pool_query": "pool_query"}[layer[-1]] + ".weight"
            state[name] = weights[used[0]].T
        elif node.op_type == "Exp" and used:
            state["time_enc.log_omega"] = weights[used[0]].reshape(-1)
        elif node.op_type == "Add" and used and weights[used[0]].shape == (1, 1, 32):
            state["time_enc.phase"] = weights[used[0]].reshape(-1)
    model = build_binml_lsst_v2()
    model.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in state.items()}, strict=True)
    return model.eval()


def without_host(meta: np.ndarray) -> np.ndarray:
    """Blank every field that says whether, or by which catalogue, a host was matched."""
    m = np.array(meta, dtype=np.float32, copy=True)
    m[..., list(HOST_FIELDS)] = 0.0
    return m
