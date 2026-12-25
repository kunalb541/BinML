"""Read-only review hints for close VSX counterparts of Rubin alerts."""
from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional, Sequence

from pipeline.lsst.classes_lsst import CLASS_NAMES_LSST
from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2


_RUBIN_CLASSES = frozenset(CLASS_NAMES_LSST + CLASS_NAMES_LSST_V2)
_RR_LYRAE = {"RRAB", "RRC", "RRD", "RRL", "RR LYR", "RR LYRAE", "RRLYR", "RRLYRAE", "RR_LYRAE"}
_ECLIPSING = {"EA", "EB", "EW"}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def catalog_review(
    row: Dict[str, Any], matches: Sequence[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Suggest a visual check of a high-confidence classification and a nearby VSX label.

    Compare the sky-prior score to a single measured VSX match. The probability,
    separation and binary period cutoffs only control review volume. Even a close
    variable can be unrelated to the alert.
    """
    model = row.get("top_class")
    prob = row.get("top_prob")
    if not isinstance(model, str) or model not in _RUBIN_CLASSES:
        return None
    if not _finite(prob) or not 0.90 <= prob <= 1:
        return None

    vsx = [m for m in matches or () if isinstance(m, dict) and m.get("catalog") == "VSX"]
    if len(vsx) != 1:
        return None
    match = vsx[0]
    sep = match.get("sep_arcsec")
    if match.get("status") != "ok" or match.get("matched") is not True:
        return None
    if not _finite(sep) or not 0 <= sep <= 1:
        return None
    raw = match.get("raw") or {}
    if not isinstance(raw, dict) or raw.get("n_within_radius", 1) != 1:
        return None

    # Exact types only. Preserve uncertainty markers and compound labels so
    # they fail the allowlist instead of being mistaken for a definite type.
    kind = str(match.get("otype") or "").strip().upper()
    days = match.get("period_days")
    if days is not None and (not _finite(days) or days <= 0):
        return None
    if kind in _RR_LYRAE:
        expected = "RRL"
    elif kind in _ECLIPSING and days is not None and days <= 1:
        expected = "EB"
    else:
        return None
    if model == expected:
        return None

    return {
        "catalog": "VSX",
        "catalog_type": kind,
        "catalog_class": expected,
        "model_class": model,
        "model_prob": prob,
        "sep_arcsec": sep,
        "period_days": days,
        "match_name": match.get("match_name"),
        "post_score": match.get("post_score") is True,
    }


def _stored_review(row) -> Optional[Dict[str, Any]]:
    """Accept evidence only for the stored target at the current observation."""
    payload = json.loads(row["enrich_json"])
    if not isinstance(payload, dict) or payload.get("dia_object_id") != row["dia_object_id"]:
        return None
    ra, dec, mjd = row["ra_deg"], row["dec_deg"], row["latest_mjd"]
    if not (_finite(ra) and 0 <= ra <= 360 and _finite(dec) and -90 <= dec <= 90 and _finite(mjd)):
        return None
    for field, expected in (("ra_deg", ra), ("dec_deg", dec)):
        value = payload.get(field)
        if not _finite(value) or value != expected:
            return None
    # Older batches recorded the epoch only in the SQLite columns.
    for field in ("enriched_mjd", "latest_mjd"):
        if field in payload and (not _finite(payload[field]) or payload[field] != mjd):
            return None
    matches = payload.get("matches")
    if not isinstance(matches, list) or not all(isinstance(m, dict) for m in matches):
        return None
    review = catalog_review({"top_class": row["top_class_sky"], "top_prob": row["top_prob_sky"]}, matches)
    if review is None:
        return None
    match = next(m for m in matches if m.get("catalog") == "VSX")
    provider = match.get("provider", "AAVSO VSX")
    if not isinstance(provider, str) or not provider.strip():
        return None
    if review["match_name"] is not None and not isinstance(review["match_name"], str):
        return None
    return {
        "dia_object_id": row["dia_object_id"], "latest_mjd": mjd,
        "model_stage": row["model_stage"], **review, "provider": provider,
    }


def catalog_review_summary(store) -> Dict[str, Any]:
    """Count current VSX disagreements and return the newest ten in one read."""
    def read(con):
        total, items = 0, []
        rows = con.execute("""
            SELECT dia_object_id, latest_mjd, ra_deg, dec_deg, model_stage,
                   top_class_sky, top_prob_sky, enrich_json
            FROM lsst_alerts
            WHERE vsx_type IS NOT NULL AND top_prob_sky >= 0.90
              AND enrich_json IS NOT NULL AND latest_mjd = enriched_mjd
            ORDER BY latest_mjd DESC, dia_object_id ASC
        """)
        for row in rows:
            try:
                review = _stored_review(row)
            except (TypeError, ValueError, OverflowError, RecursionError):
                # A malformed legacy record must not break the public status route.
                continue
            if review is not None:
                total += 1
                if len(items) < 10:
                    items.append(review)
        return {"total": total, "items": items}

    return store._exec_read(read)
