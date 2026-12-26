"""Fit the physics stage on all labels, keep it in one JSON file, and score single objects with NumPy.

    stage = PhysicsStage.load("experimental/rubin_dr4/model/stage.json.gz")
    stage.score(live, dia_sources, gaia)

`live` is the 20-class answer that the site stores today. `dia_sources` are the Fink rows it already downloads.
`gaia` is the nearest Gaia DR4 source with the archive's column names plus `sep` in arcsec, or None.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experimental.rubin_dr4 import stage as M
from experimental.rubin_dr4 import trees as T
from experimental.rubin_dr4.features import object_features, physics_flags
from experimental.rubin_dr4.labels import star_flag

VERSION = "rubin-physics-stage-1"
GAIA_COLUMNS = ("sep", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error", "phot_g_mean_mag", "bp_rp",
                "classprob_dsc_combmod_quasar", "classprob_dsc_combmod_galaxy")
SOURCE_COLUMNS = ("midpointMjdTai", "band", "psfFlux", "psfFluxErr", "scienceFlux", "templateFlux", "apFlux", "reliability", "isDipole",
                  "extendedness", "psfChi2", "psfNdata", "ixx", "iyy", "ixxPSF", "iyyPSF")
MAY_BE_ABSENT = ("extendedness", "ixx", "iyy")  # Fink leaves a column out when Rubin never measured it for the object
UNUSED = ("ra", "dec", "raErr", "decErr")  # the feature code reads them, the stage does not
MIN_DETECTIONS = 3


def _true(v) -> bool:
    """A flag as web services send it: True, 1, "true" or "True"."""
    return str(v).strip().lower() in ("true", "1", "1.0")


def _need(names, given, what: str) -> None:
    missing = [c for c in names if c not in given]
    if missing:
        raise ValueError(f"{what} lacks {', '.join(missing)}")


def training_sets(labels: pd.DataFrame, near: pd.Series, long_history: pd.Series) -> dict:
    """Rows, targets and weights of each learned part. One place, so that tests and the final fit cannot differ."""
    typed, weak = labels.domain == "transient", labels.weak_transient.astype(bool)
    agn = (labels.domain == "agn") & ~labels.dev.astype(bool)
    domain = labels.domain.mask(weak, "transient")
    static = domain.notna() & ~((labels.domain == "variable") & (labels.cls == "other"))
    ranked = labels.domain.isin(["agn", "variable"]) & labels.cls.isin(M.RANK_LABELS[:-1] + ("AGN", "other"))
    split = agn | typed | (weak & ~long_history.reindex(labels.index).eq(True))
    return dict(
        static=(static, (domain == "static"), pd.Series(M.static_weights(domain[static], ~near[static]), index=labels.index[static])),
        rank=(ranked, labels.cls.map({k: i for i, k in enumerate(M.RANK_LABELS)}), None),
        agn=(split, agn, pd.Series(M.agn_weights(agn[split], ~near[split], typed[split]), index=labels.index[split])))


def fit(x: pd.DataFrame, gaia: pd.DataFrame, labels: pd.DataFrame, live: np.ndarray, folds: np.ndarray, threads: int = 2) -> dict:
    """All learned parts as plain data. `folds` are sky cells, used only to weigh physics against the live score."""
    a = x[list(M.PHOTOMETRY)].astype(float)
    near = gaia.sep <= 0.7
    ag = pd.concat([a, M.gaia_features(gaia)], axis=1)
    s = training_sets(labels, near, physics_flags(x)["long"])
    rows, y, w = s["static"]
    static = M.fit_static(a[rows], y[rows], w[rows], threads=threads)
    rows, y, _ = s["rank"]
    rank = M.fit_rank(a[rows], y[rows].astype(int).to_numpy(), threads=threads)
    rows = rows & near
    rank_gaia = M.fit_rank(ag[rows], y[rows].astype(int).to_numpy(), threads=threads)
    rows, y, w = s["agn"]
    agn = M.fit_agn(a[rows], y[rows], w[rows], threads=threads)
    held = pd.Series(np.nan, index=x.index)
    for k in np.unique(folds):
        fit_rows, test = rows & (folds != k), rows & (folds == k)
        if test.any():
            held[test] = M.fit_agn(a[fit_rows], y[fit_rows], w[fit_rows], threads=threads).predict(a[test], raw_score=True, num_threads=threads)
    odds = pd.Series(M.log_odds(live), index=x.index)
    use = rows & held.notna() & odds.notna() & ~labels.dev.astype(bool)
    coef = M.fit_blend(held[use], odds[use], y[use], w[use])
    return dict(version=VERSION, photometry=list(M.PHOTOMETRY), gaia=list(M.GAIA), outputs=list(M.OUT), blend=[float(c) for c in coef],
                static=T.export(static), rank=T.export(rank), rank_gaia=T.export(rank_gaia), agn=T.export(agn),
                rows={k: int(v[0].sum()) for k, v in s.items()})


class PhysicsStage:
    def __init__(self, model: dict):
        if model.get("version") != VERSION or tuple(model["photometry"]) != M.PHOTOMETRY or tuple(model["gaia"]) != M.GAIA:
            raise ValueError("The model file does not belong to this code")
        self.model = model

    @classmethod
    def load(cls, path) -> "PhysicsStage":
        raw = Path(path).read_bytes()
        return cls(json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw))

    def save(self, path) -> None:
        Path(path).write_bytes(gzip.compress(json.dumps(self.model, separators=(",", ":")).encode(), mtime=0))

    def table(self, live: np.ndarray, x: pd.DataFrame, gaia: pd.DataFrame) -> np.ndarray:
        """Final probabilities in `stage.OUT` order for many objects."""
        m = self.model
        a = x[list(M.PHOTOMETRY)].astype(float)
        near = (gaia.sep <= 0.7).to_numpy()
        ag = pd.concat([a, M.gaia_features(gaia)], axis=1).to_numpy(float)
        a = a.to_numpy(float)
        n = len(M.RANK_LABELS)
        rank = np.where(near[:, None], T.softmax(T.predict(m["rank_gaia"], ag, n)), T.softmax(T.predict(m["rank"], a, n)))
        agn = M.blend(T.predict(m["agn"], a), M.log_odds(live), np.asarray(m["blend"]))
        return M.combine(live, T.sigmoid(T.predict(m["static"], a)), rank, star_flag(gaia).to_numpy(), agn)

    def score(self, live: dict, dia_sources, gaia: dict | None = None) -> dict | None:
        """One object. None means that there is nothing to add: the live model gave no class ("Flat"), or there are
        fewer than 3 detections. Missing input raises an error, so that a failed request or a wiring mistake cannot
        pass as an answer. `gaia=None` means that Gaia has no source there, not that the lookup failed."""
        if not isinstance(live, dict):
            raise TypeError("live must be a dictionary of class probabilities")
        if "Flat" in live:
            return None
        if set(live) != set(M.LIVE):
            raise ValueError(f"live must hold the 20 live classes, not {sorted(set(live) ^ set(M.LIVE))}")
        values = np.array([live[c] for c in M.LIVE], dtype=float)
        if not (np.isfinite(values).all() and (values >= 0).all() and values.sum() > 0):
            raise ValueError("live must hold 20 probabilities")
        if dia_sources is None:
            raise ValueError("dia_sources is missing. Ask Fink again before scoring")
        d = pd.DataFrame(list(dia_sources))
        if len(d) < MIN_DETECTIONS:
            return None
        d.columns = [str(c).removeprefix("r:") for c in d.columns]
        _need([c for c in SOURCE_COLUMNS if c not in MAY_BE_ABSENT], d.columns, "dia_sources")
        if gaia is not None:
            _need(GAIA_COLUMNS, gaia, "gaia")
        if "glint_trail" in d:
            d = d[~d["glint_trail"].map(_true)]  # as in training
        d = d.reindex(columns=SOURCE_COLUMNS)
        numbers = [c for c in d if c not in ("band", "isDipole")]
        d[numbers] = d[numbers].apply(pd.to_numeric, errors="coerce")
        d["isDipole"] = d["isDipole"].map(_true)
        d[list(UNUSED)], d["diaObjectId"] = 0.0, "x"
        x = object_features(d)
        if x.empty or x["n"].iloc[0] < MIN_DETECTIONS:
            return None
        x = x.reindex(columns=M.PHOTOMETRY)  # short light curves have no variability timescale
        g = pd.DataFrame([gaia or {}], columns=GAIA_COLUMNS, index=x.index).apply(pd.to_numeric, errors="coerce").astype(float)
        p = self.table(M.live_matrix(pd.Series([live])), x, g)
        top = str(M.decide(p)[0])
        family = lambda names: float(sum(p[0, M.OUT.index(c)] for c in names))
        return dict(model=VERSION, top_class=top, top_prob=float(p[0, M.OUT.index(top)]), set_95=M.confidence_set(p[0]),
                    probabilities={c: float(v) for c, v in zip(M.OUT, p[0])},
                    families={"Transient": family(M.TRANSIENT), "AGN": family(("AGN",)), "Residual": family(("Residual",)),
                              "Star": family([c for c in M.OUT if c not in M.TRANSIENT + ("AGN", "Residual")])})
