"""Scorecard for Rubin classifications that does not depend on the model's own development set.

Two kinds of evidence are kept apart:

  contradictions   physical checks that need no label (a supernova call on a Milky Way star, or with
                   significant flux of both signs). They bound how good a list can possibly be.
  references       agreement with independent labels (Gaia DR4, SDSS, VSX, TNS types).

All intervals resample whole sky cells, because objects in one deep field share templates, cadence
and artifacts and are not independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SUPERNOVA = ("SNIa", "SNIa-91bg", "SNIax", "SNIbc", "SNII", "SLSN-I")
TRANSIENT = SUPERNOVA + ("TDE", "KN", "ILOT", "CART", "PISN")
PERIODIC = ("RRL", "EB", "Delta-Scuti", "Cepheid")
REVIEW_SCORE = 0.9


# Rubin deep fields (degrees). Each one shares templates and cadence, so it is a single cell even
# where a regular grid would cut through it.
DEEP_FIELDS = {"COSMOS": (150.11, 2.23), "XMM-LSS": (35.57, -4.82), "ELAIS-S1": (9.45, -44.02), "ECDFS": (52.98, -28.12),
               "EDFS": (61.2, -48.5), "M49": (187.4, 8.0)}


def sky_cell(ra: pd.Series, dec: pd.Series, size: float = 10.0, field_radius: float = 4.0) -> pd.Series:
    """Unit of independence on the sky: a whole deep field, or a coarse cell elsewhere."""
    ra = ra % 360
    band = np.floor((dec + 90) / size).astype(int)
    width = size / np.maximum(np.cos(np.radians(band * size - 90 + size / 2)), 0.1)
    out = (band.astype(str) + "_" + np.floor(ra / width).astype(int).astype(str)).rename("cell")
    for name, (r0, d0) in DEEP_FIELDS.items():
        dx = ((ra - r0 + 180) % 360 - 180) * np.cos(np.radians(d0))
        out = out.mask(np.hypot(dx, dec - d0) <= field_radius, name)
    return out


def cluster_interval(value: np.ndarray, cells: np.ndarray, draws: int = 1000, seed: int = 0) -> list[float] | None:
    """95% interval of a mean from resampling whole cells. None when fewer than three cells contribute."""
    value = np.asarray(value, dtype=float)
    _, c = np.unique(np.asarray(cells), return_inverse=True)
    k = c.max() + 1 if len(c) else 0
    if k < 3:
        return None
    total, count = np.bincount(c, value, k), np.bincount(c, minlength=k)
    pick = np.random.default_rng(seed).integers(0, k, (draws, k))
    m = total[pick].sum(1) / count[pick].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def rate(value, cells) -> dict:
    value = np.asarray(value, dtype=float)
    return {"n": int(len(value)), "rate": float(value.mean()) if len(value) else None,
            "interval_95": cluster_interval(value, cells) if len(value) else None}


def family(cls) -> str:
    c = str(cls)
    if c in ("Residual", "Other star"):
        return "not transient"
    if c in ("Flat", "AGN"):
        return c
    if c in TRANSIENT:
        return "transient"
    return "variable"


def contradictions(pred: pd.DataFrame, star: pd.Series, flags: pd.DataFrame) -> dict:
    """Share of supernova-family calls that a physical check contradicts.

    `flags.flip` marks significant flux of both signs. `flags.long` is reported but is not part of
    `any`, because several typed long-lived supernovae also trigger it.
    """
    s = pred[pred.top_class.isin(SUPERNOVA)]
    st = star.reindex(s.index).eq(True)
    fl = flags.reindex(s.index)
    flip, long = fl.flip.eq(True), fl.long.eq(True)
    out = {"supernova_calls": int(len(s)), "on_milky_way_star": rate(st, s.cell), "both_signs": rate(flip, s.cell),
           "any": rate(st | flip, s.cell), "long_history_warning": rate(long, s.cell)}
    hi = s.top_prob >= REVIEW_SCORE
    out["high_score"] = {"supernova_calls": int(hi.sum()), "any": rate((st | flip)[hi], s.cell[hi])}
    return out


def references(pred: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Agreement per reference domain, with the confusions that cost the most."""
    d = pred.join(labels[["domain", "cls", "source"]], how="inner")
    d = d[d.domain.notna()]
    fam = d.top_class.map(family)
    out: dict = {}
    s = d.domain == "static"
    out["static"] = {"called_transient": rate(fam[s] == "transient", d.cell[s]), "recognised": rate(fam[s] == "not transient", d.cell[s]),
                     "deferred": rate(fam[s] == "Flat", d.cell[s])}
    a = d.domain == "agn"
    out["agn"] = {"recall": rate(d.top_class[a] == "AGN", d.cell[a]), "called_transient": rate(fam[a] == "transient", d.cell[a])}
    v = (d.domain == "variable") & (d.cls != "other")
    out["variable"] = {"exact": rate(d.top_class[v] == d.cls[v], d.cell[v]), "by_class": {
        k: rate(d.top_class[v & (d.cls == k)] == k, d.cell[v & (d.cls == k)]) for k in sorted(d.cls[v].unique())}}
    t = d.domain == "transient"
    ok = pd.Series([_family_match(p, r) for p, r in zip(d.top_class[t], d.cls[t])], index=d.index[t], dtype=float)
    out["transient"] = {"kept_as_transient": rate(fam[t] == "transient", d.cell[t]), "family": rate(ok, d.cell[t]),
                        "rejected": int((fam[t] == "not transient").sum())}
    pur = {}
    for k, q in d.groupby("top_class"):
        same_family = np.array([_family_match(p, r) for p, r in zip(q.top_class, q.cls)], dtype=bool)
        good = (q.cls == k) | ((q.domain == "transient") & same_family)
        pur[k] = {"referenced": int(len(q)), "agree": int(good.sum())}
    out["by_called_class"] = pur
    return out


def _family_match(pred: str, ref: str) -> bool:
    groups = {"SNIa": ("SNIa", "SNIa-91bg", "SNIax"), "SNII": ("SNII",), "SNIbc": ("SNIbc",), "SLSN": ("SLSN-I",), "TDE": ("TDE",)}
    return pred in groups.get(ref, (ref,))


def calibration(score: np.ndarray, correct: np.ndarray, bins: int = 10) -> dict:
    """Expected calibration error over score quantiles, plus the signed gap (positive = overconfident).

    Equal scores always share a bin. Splitting them would invent an error that is not there.
    """
    score, correct = np.asarray(score, float), np.asarray(correct, float)
    if not len(score):
        return {"n": 0, "ece": None, "gap": None}
    edges = np.unique(np.quantile(score, np.linspace(0, 1, bins + 1)[1:-1]))
    b = np.searchsorted(edges, score, side="left")
    e = sum(abs(score[b == k].mean() - correct[b == k].mean()) * (b == k).mean() for k in np.unique(b))
    return {"n": int(len(score)), "ece": float(e), "gap": float(score.mean() - correct.mean())}


# Limits are set on physical grounds and on what a user of a supernova list can tolerate. They were
# written before any replacement model was scored.
GATES = (
    ("supernova calls on a Milky Way star", ("contradictions", "on_milky_way_star", "rate"), "max", 0.02),
    ("supernova calls contradicted by any check", ("contradictions", "any", "rate"), "max", 0.05),
    ("static stars called transients", ("references", "static", "called_transient", "rate"), "max", 0.05),
    ("typed transients kept as transients", ("references", "transient", "kept_as_transient", "rate"), "min", 0.90),
    ("typed transients rejected as residuals", ("references", "transient", "rejected"), "max", 0),
    ("AGN recall", ("references", "agn", "recall", "rate"), "min", 0.80),
    ("RR Lyrae recall", ("references", "variable", "by_class", "RRL", "rate"), "min", 0.90),
    ("eclipsing binary recall", ("references", "variable", "by_class", "EB", "rate"), "min", 0.75),
)


def check_gates(card: dict, gates=GATES) -> list[dict]:
    out = []
    for name, path, kind, limit in gates:
        v = card
        for p in path:
            v = v.get(p) if isinstance(v, dict) else None
        ok = None if v is None else bool(v <= limit if kind == "max" else v >= limit)
        out.append({"gate": name, "value": v, "limit": limit, "kind": kind, "passed": ok})
    return out


def scorecard(pred: pd.DataFrame, labels: pd.DataFrame, flags: pd.DataFrame, exclude: pd.Series | None = None) -> dict:
    """`pred` needs top_class, top_prob and cell. `exclude` marks development objects.

    Contradictions use every object. References use only objects outside `exclude`, except typed
    transients: nearly all of them were used in development, so they are kept and counted separately.
    """
    typed = labels.domain == "transient"
    keep = pd.Series(True, index=labels.index) if exclude is None else ~exclude.reindex(labels.index).eq(True)
    lab = labels[keep | typed]
    card = {"objects": int(len(pred)), "classes": pred.top_class.value_counts().to_dict(),
            "contradictions": contradictions(pred, labels.star, flags), "references": references(pred, lab),
            "typed_transients_outside_development": int((typed & keep).sum())}
    card["gates"] = check_gates(card)
    return card
