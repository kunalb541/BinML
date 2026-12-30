"""Saturated points in Fink's light curves reach no model, as in the ANTARES reader, and are kept in the archive."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from broker import lsst_enrichment as enrich
from broker.ingest import fink_lsst as fink
from broker.lsst_db import LSSTAlertStore

OID = "170028512676676006"
AsyncClient = httpx.AsyncClient


def _score(tok):
    name = "Flat" if tok["n_valid"] < 4 else "AGN"
    return dict(top_class=name, top_prob=1., top_class_plasticc=name, top_prob_plasticc=1., probabilities={}, probabilities_plasticc={},
                superclass_probabilities={}, conformal_set_95=[], conformal_set_size=0, conformal_set_95_plasticc=[], mahalanobis_norm_score=.5,
                is_ood_95=False, is_ood_99=False, epistemic_jsd=.01, is_class99_anomaly_candidate=False, n_valid_obs=int(tok["n_valid"]))


scorer = SimpleNamespace(is_v2=True, score_one=_score)


def point(day, *flags, flux=500., band="r", **extra):
    return {"r:diaObjectId": OID, "r:diaSourceId": str(3137000000000000 + int(day * 10)), "r:midpointMjdTai": 61000. + day, "r:band": band,
            "r:psfFlux": flux, "r:psfFluxErr": 10., "r:ra": 25., "r:dec": 0., "r:glint_trail": False,
            "r:pixelFlags_offimage": False, "r:pixelFlags_saturated": False, **{"r:" + f: True for f in flags}, **extra}


def forced(day, flux=450., band="r"):
    return {"r:diaObjectId": OID, "r:midpointMjdTai": 61000. + day, "r:band": band, "r:psfFlux": flux, "r:psfFluxErr": 10.}


def score(src, fp=()):
    return fink.score_fink_object_payload(OID, src, list(fp), None, scorer)


def test_a_saturated_point_and_its_forced_measurement_reach_no_model_and_stay_in_the_archive():
    src = [point(0), point(1), point(2), point(3, "pixelFlags_saturated", flux=9000.)]
    r = score(src, [forced(3, 8000.), forced(3, 400., "g"), forced(4)])
    phot = r["raw_photometry"]
    assert [(m, b) for m, b in zip(phot["mjd"], phot["band"])] == [(61000., "r"), (61001., "r"), (61002., "r"), (61003., "g"), (61004., "r")]
    kept = phot["flagged"]
    assert kept["mjd"] == [61003., 61003.] and kept["detected"] == [True, False] and kept["dia_source_id"] == ["3137000000000030", None]
    assert kept["flux_fluxcal"] == [pytest.approx(9000 * fink.NJY_TO_FLUXCAL, abs=1e-4), pytest.approx(8000 * fink.NJY_TO_FLUXCAL, abs=1e-4)]
    assert r["live_meta"]["n_filtered_artifacts"] == 1 and r["live_meta"]["latest_mjd"] == 61004.


def test_three_usable_points_beside_a_saturated_one_are_flat():
    assert score([point(d) for d in range(4)])["score"]["top_class"] == "AGN"
    r = score([point(0), point(1), point(2), point(3, "pixelFlags_saturated")])
    assert r["score"]["n_valid_obs"] == 3 and r["score"]["top_class"] == "Flat"


@pytest.mark.parametrize("flag", ["glint_trail", "pixelFlags_offimage"])
def test_the_other_flags_work_as_before_and_are_kept_too(flag):
    r = score([point(0), point(1), point(2, flag)], [forced(2)])
    assert r["raw_photometry"]["mjd"] == [61000., 61001., 61002.] and r["raw_photometry"]["detected"] == [True, True, False]
    assert r["raw_photometry"]["flagged"]["mjd"] == [61002.] and r["live_meta"]["n_filtered_artifacts"] == 1


def test_a_curve_without_flags_is_unchanged():
    r = score([point(d) for d in range(5)], [forced(6)])
    assert "flagged" not in r["raw_photometry"] and r["live_meta"]["n_filtered_artifacts"] == 0 and r["score"]["n_valid_obs"] == 6


@pytest.mark.parametrize("value", [None, "nan", "text", float("inf")])
def test_unreadable_values_of_a_flagged_point_stay_empty(value):
    kept = score([point(0), point(1, "pixelFlags_saturated", flux=value)])["raw_photometry"]["flagged"]
    assert kept["flux_fluxcal"] == [None] and kept["mjd"] == [61001.]


def test_an_object_with_saturated_points_only_is_stored_as_flat(tmp_path):
    store = LSSTAlertStore(tmp_path / "x.db")

    def save(src, fp=()):
        r = score(src, fp)
        store.upsert_alert(dia_object_id=OID, score=r["score"], live_meta=r["live_meta"], raw_photometry=r["raw_photometry"], fink_tag="in_tns", source_broker="fink")
        return store.get_alert(OID), store.get_lightcurve(OID)

    alert, curve = save([point(1, "pixelFlags_saturated"), point(2, "pixelFlags_saturated")], [forced(2)])
    assert (alert["top_class"], alert["n_valid_obs"], alert["n_dia_sources"], alert["latest_mjd"]) == ("Flat", 0, 2, 61002.)
    assert curve["mjd"] == [] and curve["flagged"]["detected"] == [True, True, False]
    alert, curve = save([point(1, "pixelFlags_saturated"), point(1.5)])
    assert alert["n_valid_obs"] == 1 and curve["mjd"] == [61001.5] and curve["flagged"]["mjd"] == [61001.]


def test_no_point_at_all_is_still_an_error():
    with pytest.raises(ValueError, match="No valid finite"):
        score([point(1, flux="text")])


@pytest.mark.parametrize("name, other", [("r:midpointMjdTai", "midpointMjdTai"), ("r:midpointMjdTai", "midPointMjdTai"),
                                         ("r:midpointMjdTai", "mjd"), ("r:band", "band"), ("r:band", "filterName")])
@pytest.mark.parametrize("empty", [True, False])
def test_a_forced_measurement_is_matched_under_every_name_that_the_adapter_reads(name, other, empty):
    row = forced(3)
    row[other] = row.pop(name)
    if empty:
        row[name] = None
    src = [point(0), point(1), point(2), point(3, "pixelFlags_saturated")]
    r = score(src, [row])
    assert r["score"]["n_valid_obs"] == 3 and r["raw_photometry"]["flagged"]["detected"] == [True, False]
    # The adapter does read this row when nothing is saturated.
    assert score(src[:3], [row])["score"]["n_valid_obs"] == 4


def test_a_saturated_point_is_found_under_the_other_flag_name():
    row = point(3, **{"r:pixelFlags_saturated": None})
    row["pixelFlags_saturated"] = True
    assert score([point(0), row])["score"]["n_valid_obs"] == 1


def test_the_position_survives_when_every_detection_is_saturated():
    old, new = point(1, "pixelFlags_saturated"), point(2, "pixelFlags_saturated", **{"r:ra": 26.})
    for fp in ([], [forced(5)]):
        meta = score([new, old], fp)["live_meta"]
        assert (meta["ra"], meta["dec"], meta["dia_object_id"]) == (26., 0., OID)
    row = {"r:diaObjectId": OID, "r:ra": 27., "r:dec": None}
    meta = fink.score_fink_object_payload(OID, [new], [], row, scorer)["live_meta"]
    assert (meta["ra"], meta["dec"]) == (27., 0.)


def test_a_stored_score_is_not_replaced_by_the_shorter_light_curve(tmp_path):
    """The new rule repairs nothing in the archive. A newer detection does."""
    store = LSSTAlertStore(tmp_path / "x.db")

    def save(r):
        store.upsert_alert(dia_object_id=OID, score=r["score"], live_meta=r["live_meta"], raw_photometry=r["raw_photometry"], fink_tag="in_tns", source_broker="fink")
        return store.get_alert(OID)

    src = [point(d) for d in range(4)]
    assert save(score(src))["n_valid_obs"] == 4
    flagged = [*src[:3], point(3, "pixelFlags_saturated")]
    assert save(score(flagged))["n_valid_obs"] == 4 and "flagged" not in store.get_lightcurve(OID)
    alert = save(score([*flagged, point(4), point(5)]))
    assert alert["n_valid_obs"] == 5 and store.get_lightcurve(OID)["flagged"]["mjd"] == [61003.]


def _refinement_inputs(rows, how, monkeypatch):
    asked = []

    def answer(request):
        body = json.loads(request.content)
        asked.append((request.url.path.rsplit("/", 1)[1], body))
        if request.url.path.endswith("sources"):
            return httpx.Response(200, json=[{k: row[k] for k in body["columns"].split(",") if k in row} for row in rows])
        return httpx.Response(200, json={"b:cutout" + name: [[1.]] for name in ("Science", "Template", "Difference")})

    model = SimpleNamespace(v91_physics_fusion=True)
    if how == "worker":
        with httpx.Client(transport=httpx.MockTransport(answer)) as client:
            return enrich.fetch_fink_cutouts_and_sources_sync(OID, model, client=client), asked
    monkeypatch.setattr(enrich.httpx, "AsyncClient", lambda **kw: AsyncClient(transport=httpx.MockTransport(answer)))
    return asyncio.run(enrich.fetch_fink_cutouts_and_sources_async(OID, model)), asked


@pytest.mark.parametrize("how", ["worker", "web"])
def test_the_refinement_reads_no_saturated_detection_and_none_picks_its_image(how, monkeypatch):
    bright, faint = point(3, "pixelFlags_saturated", **{"r:snr": 1e7}), point(2, **{"r:snr": 20.})
    got, asked = _refinement_inputs([bright, faint], how, monkeypatch)
    assert [r["r:diaSourceId"] for r in got["dia_sources"]] == [faint["r:diaSourceId"]] == [got["dia_source_id"]]
    assert [body["diaSourceId"] for path, body in asked if path == "cutouts"] == [faint["r:diaSourceId"]]
    got, asked = _refinement_inputs([bright], how, monkeypatch)
    assert got is None and [path for path, _ in asked] == ["sources"]
    got, _ = _refinement_inputs([dict(bright, **{"r:pixelFlags_saturated": False}), faint], how, monkeypatch)
    assert len(got["dia_sources"]) == 2 and got["dia_source_id"] == bright["r:diaSourceId"]
