"""LightGBM trees as plain arrays, evaluated with NumPy only, so that the live site needs no new package."""
from __future__ import annotations

import numpy as np


def export(booster) -> list[dict]:
    """One dict per tree: feature, threshold, children (negative = leaf), side for missing values, leaf values."""
    out = []
    for t in booster.dump_model()["tree_info"]:
        nodes, leaves = [], []

        def walk(node) -> int:
            if "leaf_value" in node:
                leaves.append(float(node["leaf_value"]))
                return -len(leaves)
            if node["decision_type"] != "<=":
                raise ValueError("Only numeric splits are supported")
            k = len(nodes)
            nodes.append(None)
            missing = node["missing_type"]
            if missing == "Zero":
                raise ValueError("Zero-as-missing is not supported")
            # Without missing values in training LightGBM reads NaN as zero.
            left = bool(node["default_left"]) if missing == "NaN" else 0.0 <= float(node["threshold"])
            a, b = walk(node["left_child"]), walk(node["right_child"])
            nodes[k] = (int(node["split_feature"]), float(node["threshold"]), a, b, left)
            return k

        root = walk(t["tree_structure"])
        f, th, a, b, left = (list(x) for x in zip(*nodes)) if nodes else ([], [], [], [], [])
        out.append(dict(f=f, t=th, l=a, r=b, m=[int(x) for x in left], v=leaves, root=root))
    return out


def predict(trees: list[dict], x: np.ndarray, classes: int = 1) -> np.ndarray:
    """Raw scores, n or n x classes. Trees are stored class by class within each round, as LightGBM does."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    out = np.zeros((len(x), classes))
    rows = np.arange(len(x))
    for k, t in enumerate(trees):
        at = np.full(len(x), t["root"])
        f, th, a, b, left = (np.asarray(t[c]) for c in "ftlrm")
        while (at >= 0).any():
            i = at >= 0
            n = at[i]
            v = x[rows[i], f[n]]
            at[i] = np.where(np.where(np.isnan(v), left[n] == 1, v <= th[n]), a[n], b[n])
        out[:, k % classes] += np.asarray(t["v"])[-at - 1]
    return out[:, 0] if classes == 1 else out


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)
