"""Score single objects with NumPy from one JSON model file. `experimental/rubin_dr4/fit.py` makes that file.

    stage = PhysicsStage.load()
    stage.score(live, dia_sources, gaia, position)

`live` is the 20-class answer that the site stores today. `dia_sources` are the Fink rows it already downloads.
`gaia` is the nearest Gaia DR4 source with the archive's column names plus `sep` in arcsec, or None.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from broker.second_opinion import VERSION
from broker.second_opinion import stage as M
from broker.second_opinion import trees as T
from broker.second_opinion.features import ZP_NJY, object_features, physics_flags

GAIA_COLUMNS = ("sep", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error", "phot_g_mean_mag", "bp_rp",
                "classprob_dsc_combmod_quasar", "classprob_dsc_combmod_galaxy", "ruwe", "phot_g_n_obs", "phot_g_mean_flux_over_error")
GAIA_TYPE = "phot_variable_best_class"  # text, the only Gaia column that is not a number
SOURCE_COLUMNS = ("midpointMjdTai", "band", "psfFlux", "psfFluxErr", "scienceFlux", "templateFlux", "apFlux", "reliability", "isDipole",
                  "extendedness", "psfChi2", "psfNdata", "ixx", "iyy", "ixxPSF", "iyyPSF")
MAY_BE_ABSENT = ("extendedness", "ixx", "iyy")  # Fink leaves a column out when Rubin never measured it for the object
UNUSED = ("ra", "dec", "raErr", "decErr")  # the feature code reads them, the stage does not
MIN_DETECTIONS = 3
MODEL = Path(__file__).with_name("stage.json.gz")


def _true(v) -> bool:
    """A flag as web services send it: True, 1, "true" or "True"."""
    return str(v).strip().lower() in ("true", "1", "1.0")


def _need(names, given, what: str) -> None:
    missing = [c for c in names if c not in given]
    if missing:
        raise ValueError(f"{what} lacks {', '.join(missing)}")


def facts(x: pd.DataFrame, gaia: pd.DataFrame) -> dict:
    """What anyone can check: measured numbers for one object. They are not the reason for the answer."""
    f, g, flags = x.iloc[0], gaia.iloc[0], physics_flags(x).iloc[0]
    number = lambda v: round(float(v), 4) if np.isfinite(v) else None
    star = None
    if np.isfinite(g.sep):
        star = dict(sep_arcsec=number(g.sep), g_mag=number(g.phot_g_mean_mag), motion_mas_yr=number(np.hypot(g.pmra, g.pmdec)),
                    motion_sigma=number(np.hypot(g.pmra / g.pmra_error, g.pmdec / g.pmdec_error)), parallax_mas=number(g.parallax),
                    parallax_sigma=number(g.parallax / g.parallax_error), quasar_prob=number(g.classprob_dsc_combmod_quasar),
                    matched=bool(g.sep <= M.MATCH_ARCSEC), in_milky_way=bool(M.star_flag(gaia).iloc[0]))
        name = gaia[GAIA_TYPE].iloc[0]
        star["listed_type"] = (M.LISTED.get(name) or M.BROADER.get(name)) if star["matched"] else None
    return dict(detections=int(f["n"]), nights=int(f["n_nights"]), days=number(f["span"]), share_brighter=number(f["frac_pos"]),
                share_fainter=number(f["frac_neg"]), both_signs=bool(flags["flip"]), brightenings=int(f["episodes_pos"]),
                months_apart=bool(flags["long"]), gaia=star)


class PhysicsStage:
    def __init__(self, model: dict):
        if model.get("version") != VERSION or tuple(model["photometry"]) != M.PHOTOMETRY or tuple(model["gaia"]) != M.GAIA:
            raise ValueError("The model file does not belong to this code")
        self.model = model

    @classmethod
    def load(cls, path=MODEL) -> "PhysicsStage":
        raw = Path(path).read_bytes()
        return cls(json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw))

    def save(self, path) -> None:
        Path(path).write_bytes(gzip.compress(json.dumps(self.model, separators=(",", ":")).encode(), mtime=0))

    def table(self, live: np.ndarray, x: pd.DataFrame, gaia: pd.DataFrame) -> np.ndarray:
        """What the learned parts say, in `stage.OUT` order, for many objects. `stage.final` adds what Gaia already knows about the source.
        That is left out here because most reference labels are those same Gaia classes, so a test that used them would always pass."""
        m = self.model
        a = x[list(M.PHOTOMETRY)].astype(float)
        near = (gaia.sep <= M.MATCH_ARCSEC).to_numpy()
        ag = pd.concat([a, M.gaia_features(gaia)], axis=1).to_numpy(float)
        a = a.to_numpy(float)
        n = len(M.RANK_LABELS)
        rank = np.where(near[:, None], T.softmax(T.predict(m["rank_gaia"], ag, n)), T.softmax(T.predict(m["rank"], a, n)))
        agn = M.blend(T.predict(m["agn"], a), M.log_odds(live), np.asarray(m["blend"]))
        return M.combine(live, T.sigmoid(T.predict(m["static"], a)), rank, M.star_flag(gaia).to_numpy(), agn)

    def score(self, live: dict, dia_sources, gaia: dict | None = None, position: tuple | None = None) -> dict | None:
        """One object. None means that there is nothing to add: the live model gave no class ("Flat"), or there are
        fewer than 3 detections. Missing input raises an error, so that a failed request or a wiring mistake cannot
        pass as an answer. `gaia=None` means that Gaia has no source there, not that the lookup failed. `position` is
        (ra, dec) in degrees. It never changes the answer, a dwarf nova without a Gaia match only gets a note about its height."""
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
            _need((*GAIA_COLUMNS, GAIA_TYPE), gaia, "gaia")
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
        g = pd.DataFrame([gaia or {}], columns=GAIA_COLUMNS, index=x.index).apply(pd.to_numeric, errors="coerce").astype(float)
        p = self.table(M.live_matrix(pd.Series([live])), x.reindex(columns=M.PHOTOMETRY), g)  # short light curves have no variability timescale
        g[GAIA_TYPE] = pd.Series([(gaia or {}).get(GAIA_TYPE)], index=x.index, dtype=object)
        p, called, from_catalog = M.final(p, g)
        top = str(called[0])
        category = M.CATEGORY[top]
        found = facts(x, g)
        found["dwarf_nova_height_kpc"] = None
        # A brightening is needed: a source that only fades says nothing about how bright an outburst would look.
        if position is not None and category == "Dwarf-Nova" and x["frac_pos"].iloc[0] > 0 and not (g.sep <= M.MATCH_ARCSEC).iloc[0]:
            brightest = d["scienceFlux"].max()  # total light, not the difference
            if brightest > 0:
                found["dwarf_nova_height_kpc"] = round(float(M.disc_height(ZP_NJY - 2.5 * np.log10(brightest), *map(float, position))), 2)
        return dict(model=VERSION, category=category, category_source="gaia_dr4" if from_catalog[0] else "model",
                    category_prob=float(M.by_category(p)[0, M.CATEGORIES.index(category)]),
                    best_guess=top if top != category else None, set_95=M.confidence_set(p[0]),
                    probabilities={c: float(v) for c, v in zip(M.OUT, p[0])}, facts=found)
