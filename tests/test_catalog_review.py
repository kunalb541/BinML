"""Catalog review hints use stored evidence without running the scorer."""
from copy import deepcopy
import json

import pytest

from broker.catalog_review import catalog_review, catalog_review_summary
from broker.lsst_db import LSSTAlertStore


ROW = {"top_class": "SNIa", "top_prob": 0.97, "top_class_plasticc": "RRL", "vsx_type": "RRAB"}
VSX = {"catalog": "VSX", "matched": True, "status": "ok", "otype": "RRAB",
       "sep_arcsec": 0.196, "period_days": 0.72892, "match_name": "FASTT 451"}


def test_review_uses_sky_score_and_preserves_inputs():
    row = dict(ROW, model_stage="v9.1", probabilities={"SNIa": 0.97, "RRL": 0.03})
    matches = [{"catalog": "SIMBAD", "status": "error"},
               dict(VSX, provider="ANTARES", direct_status="error", post_score=True)]
    original = deepcopy((row, matches))
    assert catalog_review(row, matches) == {
        "catalog": "VSX", "catalog_type": "RRAB", "catalog_class": "RRL",
        "model_class": "SNIa", "model_prob": 0.97, "sep_arcsec": 0.196,
        "match_name": "FASTT 451", "period_days": 0.72892, "post_score": True,
    }
    assert (row, matches) == original


@pytest.mark.parametrize("kind", ["RRAB", "rrc", " RRD ", "RR Lyrae", "RRLyrae"])
def test_rrlyrae_and_agreement(kind):
    match = dict(VSX, otype=kind, period_days=None, sep_arcsec=1.0)
    assert catalog_review(dict(ROW, top_prob=0.90), [match])["catalog_class"] == "RRL"
    assert catalog_review(dict(ROW, top_class="RRL"), [match]) is None


@pytest.mark.parametrize("kind", ["EA", "EB", "EW"])
def test_only_short_period_binary(kind):
    match = dict(VSX, otype=kind, period_days=1)
    assert catalog_review(ROW, [match])["catalog_class"] == "EB"
    assert catalog_review(dict(ROW, top_class="EB"), [match]) is None
    for days in (None, -1, 0, 1.01, float("nan"), True):
        assert catalog_review(ROW, [dict(match, period_days=days)]) is None


@pytest.mark.parametrize("change", [
    {"status": "error"}, {"matched": False}, {"sep_arcsec": -0.1}, {"sep_arcsec": 1.001},
    {"sep_arcsec": False}, {"sep_arcsec": None}, {"sep_arcsec": float("nan")},
    {"catalog": "SIMBAD"}, {"raw": {"n_within_radius": 2}}, {"otype": "RRAB:"},
    {"otype": "RRAB+EW"}, {"otype": "RRC/DSCT"}, {"otype": "E"}, {"otype": "VAR"},
])
def test_reject_partial_uncertain_or_distant_match(change):
    assert catalog_review(ROW, [dict(VSX, **change)]) is None


def test_skip_ambiguous_sources_and_weak_or_unknown_predictions():
    assert catalog_review(ROW, []) is None
    assert catalog_review(ROW, [VSX, dict(VSX, otype="EW")]) is None
    for value in (0.8999, 1.1, None, True, "1", float("inf")):
        assert catalog_review(dict(ROW, top_prob=value), [VSX]) is None
    for label in ("Flat", "Active", "Unknown", None):
        assert catalog_review(dict(ROW, top_class=label), [VSX]) is None


@pytest.fixture
def review_store():
    store = LSSTAlertStore(":memory:")
    try:
        yield store
    finally:
        store.close()


def _insert(store, oid, *, mjd=61000, score=.97, vsx="RRAB", stale=False, data=None, **fields):
    payload = {"dia_object_id": oid, "ra_deg": 150., "dec_deg": 1., "matches": [VSX]}
    payload.update(fields)
    store._exec_write(lambda con: con.execute("""
        INSERT INTO lsst_alerts (
            dia_object_id, latest_mjd, enriched_mjd, ra_deg, dec_deg, model_stage,
            top_class_sky, top_prob_sky, top_class_pl, top_prob_pl, vsx_type, enrich_json,
            probs_sky_json, probs_pl_json, superclass_sky_json, conformal_set_sky_json,
            conformal_set_pl_json, updated_at
        ) VALUES (?, ?, ?, 150., 1., 'v9.1', 'SNIa', ?, 'RRL', .99, ?, ?,
                  '{}', '{}', '{}', '[]', '[]', '2026-12-25T00:00:00Z')
    """, (oid, mjd, mjd - .000001 if stale else mjd, score, vsx, data if data is not None else json.dumps(payload))))


def test_review_summary_counts_all_and_returns_ten_newest(review_store):
    assert catalog_review_summary(review_store) == {"total": 0, "items": []}
    for i in range(12):
        _insert(review_store, str(i), mjd=61000 + i)
    match = dict(VSX, provider="VizieR VSX", post_score=True)
    _insert(review_store, "123456789012345678", score=.90, mjd=61012, matches=[match])
    _insert(review_store, "newer-but-ambiguous", mjd=61013, matches=[VSX, VSX])
    before = review_store._exec_read(lambda c: c.total_changes)
    result = catalog_review_summary(review_store)
    assert result["total"] == 13
    assert len(result["items"]) == 10
    assert result["items"][0] == {
        "dia_object_id": "123456789012345678", "latest_mjd": 61012, "model_stage": "v9.1",
        "provider": "VizieR VSX", **catalog_review(dict(ROW, top_prob=.90), [match]),
    }
    assert [item["latest_mjd"] for item in result["items"]] == list(range(61012, 61002, -1))
    assert result["items"][1]["provider"] == "AAVSO VSX"
    assert review_store._exec_read(lambda c: c.total_changes) == before


def test_review_summary_rejects_stale_or_malformed_evidence(review_store):
    _insert(review_store, "good", matches=[dict(VSX, provider="ANTARES")], enriched_mjd=61000)
    invalid = [
        dict(stale=True), dict(score=.899), dict(vsx=None),
        dict(dia_object_id="different-object"), dict(ra_deg=150.000001),
        dict(dec_deg=True), dict(dec_deg=None), dict(enriched_mjd=61001),
        dict(latest_mjd=60999), dict(data="{bad JSON"), dict(data="null"),
        dict(matches=None), dict(matches=[None]), dict(matches=[dict(VSX, provider=[])]),
        dict(matches=[dict(VSX, match_name={})]), dict(matches=[dict(VSX, sep_arcsec=10**400)]),
    ]
    for i, fields in enumerate(invalid):
        _insert(review_store, str(i), **fields)
    result = catalog_review_summary(review_store)
    assert result["total"] == 1
    assert result["items"][0]["dia_object_id"] == "good"
    assert result["items"][0]["provider"] == "ANTARES"
    json.dumps(result, allow_nan=False)
