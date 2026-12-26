"""Offline regression checks for signed Rubin DIA photometry and ANTARES identity."""
import asyncio
import math

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from broker import lsst_api
from broker.ingest import antares_lsst

OID = 313976545432567829
SID = 170028500603895929
LID = "ANT2020gkgyq"
PATH = f"/api/v1/lsst/alerts/{OID}/antares-lightcurve"


def alert(mjd=61090.1077735384, flux=-205074.53125, oid=OID, sid=SID):
    # Representative ANTARES v2 record. The reported S/N and magnitude can
    # both be positive even for a strongly negative Rubin difference flux.
    return {
        "id": f"lsst:{sid}",
        "mjd": mjd,
        "properties": {
            "ant_survey": 4, "ant_mag": 18.120220681165883,
            "lsst_diaSource_band": "i",
            "lsst_diaSource_midpointMjdTai": mjd,
            "lsst_diaSource_diaObjectId": oid,
            "lsst_diaSource_diaSourceId": sid,
            "lsst_diaSource_snr": 204.49049377441406,
            "lsst_diaSource_psfFlux": flux,
            "lsst_diaSource_psfFluxErr": 1000.173828125,
        },
    }


def fetch(alerts, lid=LID, **kwargs):
    def handler(request):
        assert request.url.path == f"/v2/loci/{LID}/alerts"
        return httpx.Response(200, json={"data": alerts})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return antares_lsst.fetch_antares_magnitude_lightcurve(lid, client=client, **kwargs)


def test_antares_signed_sorted_single_object():
    positive = alert(mjd=61091.0, flux=205074.53125, sid=SID+1)
    positive["properties"]["lsst_diaSource_diaSourceId"] = float(SID + 1)
    limit = alert(mjd=61092.0, flux=None, sid=SID+2)
    limit["properties"].update(ant_mag=None, ant_maglim=24.1)
    ztf = {"id": "ztf:123", "mjd": 61089.0, "properties": {
        "ant_survey": 1, "ant_mag": 20, "ant_passband": "r",
    }}
    rows = [positive, ztf, alert(oid=OID+1), alert(oid=None), limit, alert()]
    with pytest.raises(ValueError, match="mixed"):
        fetch(rows)
    data = fetch(rows, dia_object_id=str(OID))
    assert data["n_points"] == 3
    assert data["survey"] == ["LSST"] * 3
    assert data["dia_object_id"] == str(OID)
    assert data["dia_source_id"] == [str(SID), str(SID+1), str(SID+2)]
    assert data["mjd"] == sorted(data["mjd"])
    expected = round(31.4 - 2.5 * math.log10(205074.53125), 4)
    assert data["mag"] == [expected, expected, None]
    assert data["mag_err"] == [0.0053, 0.0053, None]
    assert data["is_negative"] == [True, False, False]
    assert data["is_upper_limit"] == [False, False, True]
    assert data["mag_lim"][-1] == 24.1


@pytest.fixture
def route(tmp_path, monkeypatch):
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path/"alerts.db", bundle_dir=tmp_path,
        require_admin=lambda _: None, compute_sem_getter=lambda: asyncio.Semaphore(2),
    )
    api = FastAPI()
    api.include_router(router)
    ev = {"latest_mjd": 61091, "ra_deg": 13.0, "dec_deg": -1.0}
    phot = {}
    rows, links = [], []
    monkeypatch.setattr(store, "get_alert", lambda oid: ev)
    monkeypatch.setattr(store, "get_lightcurve", lambda oid: phot)
    monkeypatch.setattr(store, "link_antares_locus", lambda oid, lid: links.append((oid, lid)))
    monkeypatch.setattr(lsst_api, "find_antares_locus_by_coords", lambda ra, dec: LID)
    monkeypatch.setattr(lsst_api, "fetch_antares_magnitude_lightcurve",
                        lambda lid, **kwargs: fetch(rows, lid, **kwargs))
    with TestClient(api) as client:
        yield client, ev, phot, rows, links


@pytest.mark.parametrize("prelinked", [True, False])
def test_wrong_locus_uses_signed_local_curve_without_claiming_link(route, prelinked):
    client, ev, phot, rows, links = route
    if prelinked:
        ev["fink_main_label"] = f"ANTARES:{LID}"
    rows.append(alert(oid=OID+1))
    phot.update(
        mjd=[61091, 61089, 61090, 61088], band=["r"]*4,
        flux_fluxcal=[-80, -100, 100, 50], flux_err_fluxcal=[1]*4,
        detected=[False, True, True, True],
        dia_source_id=[None, SID, str(SID+1), SID+2],
        point_dia_object_id=[str(OID)]*3 + [str(OID+1)],
    )
    data = client.get(PATH).json()
    assert data["source"] == "rubin_converted"
    assert data["antares_locus_id"] is None and LID not in data["portal_url"]
    assert not links
    assert data["dia_source_id"] == [str(SID), str(SID+1), None]
    assert data["mag"] == [22.5, 22.5, None]
    assert data["mag_err"] == [0.0109, 0.0109, None]
    assert data["is_negative"] == [True, False, False]
    assert data["is_upper_limit"] == [False, False, True]


def test_verified_link_only_and_cache_expires_at_new_epoch(route):
    client, ev, _, rows, links = route
    rows.extend([alert(oid=OID+1), alert()])
    first = client.get(PATH).json()
    assert first["dia_source_id"] == [str(SID)]
    assert first["is_negative"] == [True]
    assert links == [(str(OID), LID)]
    rows.append(alert(mjd=61092, sid=SID+1, flux=100000))
    assert client.get(PATH).json() == first
    ev.update(latest_mjd=61092, fink_main_label=f"ANTARES:{LID}")
    second = client.get(PATH).json()
    assert second["dia_source_id"] == [str(SID), str(SID+1)]
    assert second["is_negative"] == [True, False]


def test_tokenizer_preserves_signed_flux_and_source_provenance(route):
    client, _, phot, _, _ = route
    rows = [alert(), alert(mjd=61091, oid=OID+1, sid=SID+1, flux=100000)]
    with pytest.raises(ValueError, match="mixed"):
        antares_lsst.tokenize_antares_v2_lsst_locus({"id": LID}, rows)
    # Recreate a legacy mixed blob without allowing new blended predictions.
    for row in rows:
        tok = antares_lsst.tokenize_antares_v2_lsst_locus({"id": LID}, [row])
        for key, values in tok["raw_photometry"].items():
            phot.setdefault(key, []).extend(values)
    assert phot["flux_fluxcal"][0] < 0
    assert phot["dia_source_id"] == [str(SID), str(SID+1)]
    data = client.get(PATH).json()
    assert data["dia_source_id"] == [str(SID)]
    assert data["is_negative"] == [True]
    assert data["is_upper_limit"] == [False]


def test_native_signed_njy_sorted_and_magnitude_only_is_not_assumed_positive():
    mag_only = alert(mjd=61092.0, flux=None, sid=SID+1)
    limit = alert(mjd=61093.0, flux=None, sid=SID+2)
    limit["properties"].update(ant_mag=None, ant_maglim=24.1)
    first = alert()
    missing_err = alert(mjd=61091.0, flux=750.0, sid=SID+3)
    missing_err["properties"].pop("lsst_diaSource_psfFluxErr")
    data = fetch([limit, mag_only, first, missing_err], dia_object_id=str(OID))
    assert data["mjd"][0] == first["mjd"]
    assert data["flux_njy"] == [-205074.53125, 750.0, None, None]
    assert data["flux_err_njy"] == [1000.173828125, None, None, None]
    assert data["is_upper_limit"] == [False, False, False, True]


def test_local_flux_in_njy_preserves_exact_visit_time_and_skips_limits(route):
    from pipeline.lsst.features_lsst import NJY_TO_FLUXCAL
    client, _, phot, _, _ = route
    phot.update(
        mjd=[61095.1046373645, 61095.10417082596, 61096], band=["i"]*3,
        flux_fluxcal=[107.3147, -164.5684, 42], flux_err_fluxcal=[20.8145, 20.4409, 3],
        detected=[True, True, False], dia_source_id=[SID+1, SID, None], point_dia_object_id=[OID]*3,
    )
    data = client.get(PATH).json()
    assert data["mjd"] == sorted(phot["mjd"])
    assert data["dia_source_id"] == [str(SID), str(SID+1), None]
    assert data["flux_njy"][:2] == pytest.approx([-164.5684/NJY_TO_FLUXCAL, 107.3147/NJY_TO_FLUXCAL])
    assert data["flux_err_njy"][:2] == pytest.approx([20.4409/NJY_TO_FLUXCAL, 20.8145/NJY_TO_FLUXCAL])
    assert data["flux_njy"][2] is data["flux_err_njy"][2] is None
