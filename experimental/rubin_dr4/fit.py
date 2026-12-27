"""Fit the physics stage on all labels. The site only reads the result, see `broker/second_opinion`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from broker.second_opinion import stage as M
from broker.second_opinion.features import physics_flags
from broker.second_opinion.score import VERSION

BINARY = dict(objective="binary", learning_rate=0.06, num_leaves=12, min_data_in_leaf=25, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, deterministic=True, force_row_wise=True)
MULTI = {**BINARY, "objective": "multiclass", "num_class": len(M.RANK_LABELS)}


def fit_static(x: pd.DataFrame, is_static: np.ndarray, weight: np.ndarray, trees: int = 120, seed: int = 1, threads: int = 2):
    import lightgbm as lgb
    return lgb.train({**BINARY, "seed": seed, "num_threads": threads}, lgb.Dataset(x, np.asarray(is_static, int), weight=weight), trees)


MORE_PER_CLASS = 3000  # new stars per class, or 18,000 AGN would drown everything else
EXTRA_WEIGHT = {"RRL": 3.0, "Delta-Scuti": 2.0, "Dwarf-Nova": 2.0}  # chosen on the open cells, see real_stars_protocol.md


def fit_rank(x: pd.DataFrame, y: np.ndarray, trees: int = 90, seed: int = 1, threads: int = 2, extra_weight: dict | None = None):
    """Square-root class weights: rare classes matter, but five labels must not outweigh a thousand."""
    import lightgbm as lgb
    n = np.bincount(y, minlength=len(M.RANK_LABELS))
    w = np.sqrt(n.max() / np.maximum(n, 1)) * [(extra_weight or {}).get(c, 1.0) for c in M.RANK_LABELS]
    return lgb.train({**MULTI, "seed": seed, "num_threads": threads}, lgb.Dataset(x, y, weight=w[y]), trees)


def fit_agn(x: pd.DataFrame, is_agn: np.ndarray, weight: np.ndarray, trees: int = 150, seed: int = 1, threads: int = 2):
    import lightgbm as lgb
    par = {**BINARY, "learning_rate": 0.05, "num_leaves": 10, "seed": seed, "num_threads": threads}
    return lgb.train(par, lgb.Dataset(x, np.asarray(is_agn, int), weight=weight), trees)


def agn_weights(is_agn: np.ndarray, faint: np.ndarray, typed: np.ndarray) -> np.ndarray:
    """AGN and transients count equally. So do AGN with and without a Gaia match. Typed transients get 30% of their side."""
    is_agn, faint, typed = (np.asarray(a, dtype=bool) for a in (is_agn, faint, typed))
    w = np.zeros(len(is_agn))
    for m, share in ((is_agn & faint, 0.5), (is_agn & ~faint, 0.5), (~is_agn & typed, 0.3), (~is_agn & ~typed, 0.7)):
        if m.any():
            w[m] = share / m.sum()
    return w / w.mean()


def fit_blend(physics: np.ndarray, live: np.ndarray, is_agn: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Two weights and an offset. `physics` must be out-of-fold, or its weight comes out too large."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=10.0).fit(np.column_stack([physics, live]), np.asarray(is_agn, int), sample_weight=weight)
    return np.r_[m.coef_[0], m.intercept_]


def static_weights(domain: pd.Series, faint: pd.Series) -> np.ndarray:
    """Equal total weight for star residuals and everything else, with each other domain counted equally.

    Objects without a Gaia match are the ones this head has to decide alone, so within a domain they
    get the same total weight as the matched ones.
    """
    w = pd.Series(0.0, index=domain.index)
    s = domain == "static"
    w[s] = 0.5 / max(s.sum(), 1)
    rest = [d for d in domain[~s].unique()]
    for d in rest:
        parts = [m for m in ((domain == d) & faint, (domain == d) & ~faint) if m.sum() >= 25] or [domain == d]
        for m in parts:
            w[m] = 0.5 / len(rest) / len(parts) / m.sum()
    return (w / w[w > 0].mean()).to_numpy()


def export(booster) -> list[dict]:
    """LightGBM trees for `trees.predict`. One dict per tree: feature, threshold, children (negative = leaf),
    side for missing values, leaf values."""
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


def training_sets(labels: pd.DataFrame, near: pd.Series, long_history: pd.Series) -> dict:
    """Rows, targets and weights of each learned part. One place, so that tests and the final fit cannot differ."""
    typed, weak = labels.domain == "transient", labels.weak_transient.astype(bool)
    agn = (labels.domain == "agn") & ~labels.dev.astype(bool)
    domain = labels.domain.mask(weak, "transient")
    static = domain.notna() & ~((labels.domain == "variable") & (labels.cls == "other"))
    ranked = labels.domain.isin(["agn", "variable"]) & labels.cls.isin(M.RANK_LABELS[:-1] + ("AGN", "other"))
    split = agn | typed | (weak & ~long_history.reindex(labels.index).eq(True))
    return dict(
        static=(static, (domain == "static"), pd.Series(static_weights(domain[static], ~near[static]), index=labels.index[static])),
        rank=(ranked, labels.cls.map({k: i for i, k in enumerate(M.RANK_LABELS)}), None),
        agn=(split, agn, pd.Series(agn_weights(agn[split], ~near[split], typed[split]), index=labels.index[split])))


def fit(x: pd.DataFrame, gaia: pd.DataFrame, labels: pd.DataFrame, live: np.ndarray, folds: np.ndarray, threads: int = 2, more: dict | None = None) -> dict:
    """All learned parts as plain data. `folds` are sky cells, used only to weigh physics against the live score.

    `more` holds `features`, `gaia` and `labels` of further real variables. Only the ranking of AGN and variable stars
    learns from them, because they come without a live score."""
    a = x[list(M.PHOTOMETRY)].astype(float)
    near = gaia.sep <= M.MATCH_ARCSEC
    ag = pd.concat([a, M.gaia_features(gaia)], axis=1)
    s = training_sets(labels, near, physics_flags(x)["long"])
    rows, y, w = s["static"]
    static = fit_static(a[rows], y[rows], w[rows], threads=threads)
    rows, y, _ = s["rank"]
    ra, rag, rnear, ry = a[rows], ag[rows], near[rows], y[rows].astype(int)
    setting = {}
    if more is not None:
        take = more["labels"].cls.isin(M.RANK_LABELS)
        pick = more["labels"][take].sample(frac=1, random_state=1)
        pick = pick[pick.groupby("cls").cumcount() < MORE_PER_CLASS]
        b, g = more["features"].loc[pick.index, list(M.PHOTOMETRY)].astype(float), more["gaia"].loc[pick.index]
        ra, rag = pd.concat([ra, b]), pd.concat([rag, pd.concat([b, M.gaia_features(g)], axis=1)])
        rnear = pd.concat([rnear, g.sep <= M.MATCH_ARCSEC])
        ry = pd.concat([ry, pick.cls.map(M.RANK_LABELS.index)]).astype(int)
        setting = dict(trees=200, extra_weight=EXTRA_WEIGHT)
    rank = fit_rank(ra, ry.to_numpy(), threads=threads, **setting)
    rank_gaia = fit_rank(rag[rnear], ry[rnear].to_numpy(), threads=threads, **setting)
    rows, y, w = s["agn"]
    agn = fit_agn(a[rows], y[rows], w[rows], threads=threads)
    held = pd.Series(np.nan, index=x.index)
    for k in np.unique(folds):
        fit_rows, test = rows & (folds != k), rows & (folds == k)
        if test.any():
            held[test] = fit_agn(a[fit_rows], y[fit_rows], w[fit_rows], threads=threads).predict(a[test], raw_score=True, num_threads=threads)
    odds = pd.Series(M.log_odds(live), index=x.index)
    use = rows & held.notna() & odds.notna() & ~labels.dev.astype(bool)
    coef = fit_blend(held[use], odds[use], y[use], w[use])
    return dict(version=VERSION, photometry=list(M.PHOTOMETRY), gaia=list(M.GAIA), outputs=list(M.OUT), blend=[float(c) for c in coef],
                static=export(static), rank=export(rank), rank_gaia=export(rank_gaia), agn=export(agn),
                rows={**{k: int(v[0].sum()) for k, v in s.items()}, "rank": len(ry)})
