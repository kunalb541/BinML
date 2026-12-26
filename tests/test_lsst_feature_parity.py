"""Exercise the inputs to the deployed Rubin refinements without model weights or HTTP."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from broker import lsst_enrichment as enrichment
from broker.catalogs import gaia_match
from broker.ingest import fink_lsst as fink
from broker.lsst_scorer import OnnxLSSTEnsembleScorer


OID = "313761042410242140"
NEIGHBOUR = str(int(OID) + 1)  # Indistinguishable if parsed as binary64.


def _gaia_score(match):
    # Two one-split trees probe the availability flag and the normalized M_G
    # in the actual v9.1 feature vector, irrespective of learned tree weights.
    scorer = OnnxLSSTEnsembleScorer.__new__(OnnxLSSTEnsembleScorer)
    scorer.class_names = ("A", "B")
    scorer.n_classes = 2
    scorer.is_v2 = True
    dims = {"base": 36, "fp": 15, "host": 16, "dobj": 48}
    scorer.v91_physics_fusion = {
        "version": "feature-probe", "n_features": 117,
        "std": {k: (np.zeros(d), np.ones(d)) for k, d in dims.items()},
        "present_cls": [0, 1], "shrink": 1.0, "conformal_q95": [1, 1],
        "members": [{"mean_shift": np.zeros(2), "trees": [
            ([65, -1, -1], [.5], [1], [2], [0, 0, 1]),
            ([66, -1, -1], [1.5], [1], [2], [0, 0, -1]),
        ]}],
    }
    return scorer.refine_with_physics_v91({"A": .5, "B": .5}, gaia=match)["probabilities"]["A"]


def test_gaia_catalog_matches_training_parallax_features():
    row = [123, 25, 0, 18, .3, 2, 5, 3, 2, 1, 1, .9, 0, 0, "VARIABLE", None]
    direct = gaia_match(row, .2, 1)
    fallback = enrichment.parse_antares_catalog_items([{
        "catalog_name": "gaia_dr3_gaia_source", "ra": 25, "dec": 0,
        "properties": dict(source_id=123, phot_g_mean_mag=18, parallax=2, parallax_over_error=5),
    }], coords=(25, 0))[0]["_alternative"]
    reference = dict(sep_arcsec=.2, g_mag=18, plx=2, plx_snr=5)
    legacy = dict(sep_arcsec=.2, mag_g=18, parallax=2, parallax_snr=5)
    # M_G = 18 + 5 log10(2 mas) - 10. Both tree thresholds are crossed.
    assert _gaia_score(reference) == pytest.approx(.88080)
    for match in [direct, fallback, legacy]:
        assert _gaia_score(match) == _gaia_score(reference)
    assert _gaia_score(dict(direct, parallax_mas=.2)) == pytest.approx(.73106)


@pytest.mark.parametrize("override", [
    dict(parallax_mas=None), dict(parallax_mas=float("nan")), dict(parallax_mas=-1),
    dict(parallax_mas=.05), dict(plx_snr=2), dict(sep_arcsec=2.001), dict(g_mag=None),
])
def test_gaia_unusable_parallax_has_no_absolute_magnitude(override):
    match = dict(sep_arcsec=.2, g_mag=18, parallax_mas=2, plx_snr=5)
    assert _gaia_score({**match, **override}) == .5


@pytest.mark.parametrize("refined", [[], ["B"]])
def test_refinement_does_not_revive_a_base_prediction_set(refined):
    row = {"probabilities": {"A": .55, "B": .45}, "conformal_set_95": ["A"]}
    scorer = SimpleNamespace(
        class_names=("A", "B"), v91_physics_fusion=True,
        refine_with_physics_v91=lambda *a, **kw: {
            "top_class": "B", "top_prob": .75, "probabilities": {"A": .25, "B": .75},
            "conformal_set_95": refined, "conformal_set_size": 2,
        },
    )
    update = enrichment.apply_multimodal_refinement(
        row, scorer, ra_deg=25, dec_deg=0, fink_diaobj={"r:diaObjectId": OID},
    )["score_update"]
    assert update["conformal_set_95"] == refined
    assert update["conformal_set_size"] == len(refined)


@pytest.mark.parametrize("rows, expected", [
    ([{"r:diaObjectId": NEIGHBOUR}, {"r:diaObjectId": int(OID)}], {"r:diaObjectId": int(OID)}),
    ([{"diaObjectId": OID}], {"diaObjectId": OID}),
    ([{"r:diaObjectId": NEIGHBOUR}], None),
    ([{"r:diaObjectId": float(OID)}], None),
    ([{"r:diaObjectId": OID, "diaObjectId": NEIGHBOUR}], None),
    ([{"r:diaObjectId": OID}, {"r:diaObjectId": OID, "r:ra": 2}], None),
    ([{"r:ra": 2}], None),
])
def test_interactive_fink_object_requires_one_exact_match(monkeypatch, rows, expected):
    def respond(request):
        assert json.loads(request.content)["diaObjectId"] == OID
        return httpx.Response(200, json=rows)

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    scorer = SimpleNamespace(v91_physics_fusion=True)
    assert asyncio.run(enrichment.fetch_fink_diaobject_async(OID, scorer)) == expected


def test_live_fink_selects_the_requested_object_for_each_endpoint():
    def respond(request):
        suffix = request.url.path.rsplit("/", 1)[1]
        return httpx.Response(200, json=[
            {"r:diaObjectId": NEIGHBOUR}, {"r:diaObjectId": float(OID)},
            {"r:diaObjectId": OID, "diaObjectId": NEIGHBOUR}, {"missing": True},
            {"r:diaObjectId": int(OID), "payload": suffix},
        ])

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        src, fp, obj = fink.fetch_fink_object_lightcurve(OID, client=client)
        assert src == [{"r:diaObjectId": int(OID), "payload": "sources"}]
        assert fp == [{"r:diaObjectId": int(OID), "payload": "fp"}]
        assert obj == {"r:diaObjectId": int(OID), "payload": "objects"}
        assert fink.fetch_fink_tag_oids("tag", client=client) == [NEIGHBOUR, OID]
        assert set(fink.fetch_fink_objects_batch([OID, NEIGHBOUR], client=client)) == {OID, NEIGHBOUR}
        assert fink.fetch_fink_objects_batch([OID], client=client) == {OID: obj}


def test_batch_rejects_ambiguous_context_and_rounded_ids():
    requested = []

    def respond(request):
        requested.append(json.loads(request.content)["diaObjectId"])
        return httpx.Response(200, json=[{"r:diaObjectId": OID}, {"r:diaObjectId": int(OID), "r:ra": 5}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert fink.fetch_fink_objects_batch([OID, int(OID), float(OID)], client=client) == {}
    assert requested == [OID]


def test_fink_scoring_filters_before_metadata_and_photometry():
    scorer = SimpleNamespace(is_v2=True, score_one=lambda tok: {"n_valid_obs": tok["n_valid"]})

    def source(day, **extras):
        return dict(mjd=61000.0 + day, band="r", psfFlux=500, psfFluxErr=10, **extras)

    res = fink.score_fink_object_payload(
        OID, [source(0, diaObjectId=OID, ra=25, dec=0), source(1, diaObjectId=NEIGHBOUR, ra=30)],
        [source(2, diaObjectId=float(OID)), source(3, diaObjectId=int(OID))],
        {"diaObjectId": NEIGHBOUR, "ra": 35}, scorer,
    )
    assert res["live_meta"]["ra"] == 25
    assert res["live_meta"]["dia_object_id"] == OID
    assert res["raw_photometry"]["mjd"] == [61000., 61003.]
    with pytest.raises(ValueError):
        fink.score_fink_object_payload(OID, [source(1, diaObjectId=NEIGHBOUR)], [], None, scorer)
    # Legacy single-target measurements can omit the ID column altogether.
    legacy = fink.score_fink_object_payload(OID, [source(0)], [source(2)], None, scorer)
    assert legacy["score"]["n_valid_obs"] == 2
