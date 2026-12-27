"""Exact shortcuts for the background worker. Ambiguous inputs take the ordinary path."""
from __future__ import annotations

import hashlib
import math

import numpy as np

from pipeline.lsst.features_lsst import MAX_SEQ_LEN_LSST, parse_band_array
from pipeline.lsst.features_lsst_v2 import assess_lsst_detectability, encode_lsst_metadata_v2
from .lsst_db import _decompress_json
from .tns_match import rubin_mjd_to_utc


def _inputs(row):
    """Only accept the simple, unfiltered subset of the replay API's input format."""
    from .ingest.antares_lsst import _exact_rubin_id

    phot = _decompress_json(row["lc_blob"])
    t, b, f, e, d = (phot[k] for k in ("mjd", "band", "flux_fluxcal", "flux_err_fluxcal", "detected"))
    if not t or not all(isinstance(a, list) and len(a) == len(t) for a in (t, b, f, e, d)):
        return None
    parents = phot.get("point_dia_object_id")
    if parents is not None and (not isinstance(parents, list) or len(parents) != len(t)
                                or any(_exact_rubin_id(k) != row["dia_object_id"] for k in parents)):
        return None
    if any(type(v) not in (float, int) or not math.isfinite(v) for a in (t, f, e) for v in a):
        return None
    if min(e) <= 1e-6 or not all(type(v) is bool for v in d):
        return None
    bands = parse_band_array([str(v) for v in b])
    if np.any(bands < 0):
        return None
    order = np.argsort(np.asarray(t, dtype=np.float64), kind="stable")
    arrays = tuple(np.asarray(a, dtype=dt)[order] for a, dt in zip(
        (t, bands, f, e, d), (np.float64, np.int8, np.float64, np.float64, bool)))
    meta = {name: row[name] for name in ("ra_deg", "dec_deg", "hostgal_photoz", "hostgal_photoz_err")}
    if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in meta.values()):
        return None
    times, counts = np.unique(arrays[0], return_counts=True)
    return arrays, encode_lsst_metadata_v2(**meta), times, counts.cumsum()


def _revision(columns, meta, ends):
    # Same revision as the public endpoint, including all rows tied at the last epoch.
    h = hashlib.sha256(meta.tobytes())
    for a in columns:
        h.update(a[:ends[-1]].tobytes())
    if len(ends) > 120:
        h.update(b"rubin-progressive-v1")
    return h.hexdigest()


def short_flat(row):
    """Only a pre-existing v2 Flat decision with <4 valid rows cannot be rescued by v8."""
    from .lsst_api import _replay_milestones

    parsed = _inputs(row)
    if parsed is None:
        return None
    columns, meta, times, ends = parsed
    if ends[-1] > 3 or times[-1] - times[0] >= 60:
        return None
    points = []
    for epoch, (t, end) in enumerate(zip(times, ends)):
        gate = assess_lsst_detectability(*(a[:end] for a in columns))
        if not gate["is_flat"] or gate["n_valid"] != end:
            return None
        flat, active = round(gate["p_flat"], 5), round(gate["p_active"], 5)
        points.append(dict(epoch=epoch, n_obs=int(end), n_model=int(end), mjd=float(t),
                           utc=rubin_mjd_to_utc(float(t)), dt_days=round(float(t - times[0]), 2),
                           top_class="Flat", top_prob=flat, is_flat=True,
                           probs={"Flat": round(flat, 4), "Active": round(active, 4)}))
    return dict(dia_object_id=row["dia_object_id"], revision=_revision(columns, meta, ends),
                tracked_classes=["Flat", "Active"], points=points, total_epochs=len(points),
                page=0, next_page=None, timeline_deferred=True, tns_report=None, time_gaps=[],
                milestones=_replay_milestones(points, float(times[0]), float(times[-1])))


def _layout(ends):
    """Map each epoch to its exact (batch size, trimmed width) and keep page boundaries."""
    from .lsst_api import _replay_page

    shapes = {}
    pages = []
    page = 0
    while page is not None:
        indices, page = _replay_page(len(ends), page, progressive=True)
        pages.append(indices)
        for start in range(0, len(indices), 4):
            group = indices[start:start + 4]
            shape = len(group), min(int(ends[group[-1]]), MAX_SEQ_LEN_LSST)
            shapes.update((int(i), shape) for i in group)
    return shapes, pages


def continuation(row, job, old):
    """Rebuild only consecutive compatible pages after a freshly scored preview.

    The ordinary join recomputes leaders and milestones from rounded points.
    Never feed rounded probabilities into the scorer or its raw prefix cache.
    """
    parsed = _inputs(row)
    if parsed is None:
        return None
    columns, meta, times, ends = parsed
    pts = old["points"]
    n = len(pts)
    if not (120 < n < len(times) and job["page"] > 0):
        return None
    if (_revision(columns, meta, ends[:n]) != old["revision"]
            or _revision(columns, meta, ends) != job["revision"]):
        return None
    if any(p["mjd"] != times[i] or p["n_obs"] != ends[i] or
           p["n_model"] != min(int(ends[i]), MAX_SEQ_LEN_LSST) for i, p in enumerate(pts)):
        return None
    prior, _ = _layout(ends[:n])
    shapes, pages = _layout(ends)
    reuse = []
    page = job["page"]
    while page < len(pages) and all(prior.get(i) == shapes[i] for i in pages[page]):
        reuse.extend(pts[i] for i in pages[page])
        page += 1
    if not reuse:
        return None
    return dict(dia_object_id=job["oid"], revision=job["revision"], points=reuse,
                page=job["page"], through_page=page - 1, next_page=page if page < len(pages) else None)
