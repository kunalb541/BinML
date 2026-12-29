"""The nightly completeness check and the fast reading of objects with few alerts. No external services."""
from contextlib import closing
import json
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace

import httpx
import pytest

from broker import lsst_sync as sync, stream_check as check
from broker.ingest import antares_lsst as ant, sparse_lsst as sparse
from broker.lsst_db import LSSTAlertStore

NIGHT = 61000


@pytest.fixture
def store():
    with closing(LSSTAlertStore(":memory:")) as db:
        db.set_state(check.RECENT_KEY, dict(through_mjd=NIGHT + 1.2, cursor=None, revisit_after=time.time() + 9e9))
        yield db


def _save(db, rows):
    text = ("top_class_sky", "top_class_pl", "probs_sky_json", "probs_pl_json", "superclass_sky_json",
            "conformal_set_sky_json", "conformal_set_pl_json", "updated_at")
    db._exec_write(lambda c: c.executemany(
        f"INSERT INTO lsst_alerts(dia_object_id,latest_mjd,ra_deg,top_prob_sky,top_prob_pl,{','.join(text)}) "
        f"VALUES(?,?,?,0,0,{','.join(['?'] * len(text))})", [(*row, *[""] * len(text)) for row in rows]))


def _service(monkeypatch, sky, calls=None):
    """ANTARES counts, capped as the real service does."""
    def listed(_client, piece):
        lo, hi, ra = piece
        west, east = ra or (0, 360.1)
        if calls is not None:
            calls.append(piece)
        return min(check.CAP, sum(lo <= mjd < hi and west <= r < east for _, mjd, r in sky))
    monkeypatch.setattr(check, "_listed", listed)
    monkeypatch.setattr(check, "_fink_totals", lambda *_a: dict(fink_objects=len(sky), fink_alerts=len(sky) + 5))


def test_missing_objects_are_found_read_again_and_counted_again(store, monkeypatch):
    # One exposure with more objects than ANTARES counts, and a quiet part of the night.
    sky = [(f"a{i}", NIGHT + .2, 100 + i / 1000) for i in range(12000)]
    sky += [(f"b{i}", NIGHT + .3 + i / 1e5, 50.) for i in range(400)]
    lost = [row for row in sky if row[0] in {f"b{i}" for i in range(100, 160)}]
    _save(store, [row for row in sky if row not in lost])
    _service(monkeypatch, sky)
    history = dict(mjd_hi=NIGHT - 5)
    record = check.check_stream(store, Event(), history=history)
    assert (record["listed"], record["stored"], record["missing"], record["rereads"]) == (12400, 12340, 60, 1)
    summary = check.stream_summary(store)
    assert summary["nights"][0]["night"] == "2025-11-21" and summary["nights"][0]["complete"] == .9951
    assert summary["rereading"] and summary["nights"][0]["fink_alerts"] == 12405
    # The scan receives the piece with the loss, and the completed interval does not move.
    assert check.check_stream(store, Event(), history=history) is None
    recent = sync._recent_window(store, NIGHT + 1.2, NIGHT + 1.2)
    cursor = recent["cursor"]
    assert cursor["mjd_lo"] <= lost[0][1] and lost[-1][1] < cursor["mjd_hi"] and recent["floor_mjd"] == cursor["mjd_lo"]
    assert cursor["mjd_hi"] - cursor["mjd_lo"] < .1
    assert check.check_stream(store, Event(), history=history) is None  # Still being read.
    _save(store, lost)
    page = dict(by_tag={"rubin_all": 60}, es_total_hits=400, next_offset=400, reached_end=True, scored=60)
    sync._advance_recent(store, recent, page, {})
    assert store.get_state(sync.RECENT_KEY)["through_mjd"] == NIGHT + 1.2
    record = check.check_stream(store, Event(), history=history)
    assert record["missing"] == 0 and record["rereads"] == 1 and not check.stream_summary(store)["rereading"]


def test_lasting_loss_is_reported_and_not_read_forever(store, monkeypatch):
    _service(monkeypatch, [(f"a{i}", NIGHT + .2, 10.) for i in range(300)])
    nights = {str(n): dict(listed=0, missing=0) for n in range(check.FIRST_NIGHT, NIGHT)}
    store.set_state(check.STATE, dict(nights=nights))
    rereads = 0
    for _ in range(8):
        check.check_stream(store, Event(), history=dict(done=True))
        if check.next_gap(store):
            rereads += 1
    assert rereads == check.MAX_REREADS
    summary = check.stream_summary(store)
    assert summary["missing"] == 300 and summary["nights"][0]["complete"] == 0 and not summary["rereading"]


def test_only_nights_that_both_scans_passed_are_checked(store, monkeypatch):
    calls = []
    _service(monkeypatch, [], calls)
    # The history scan is in the middle of the night before.
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT - .5))["listed"] == 0
    assert {int(piece[0]) for piece in calls} == {NIGHT}
    state = store.get_state(check.STATE)
    assert state["due"] > time.time()
    state["due"] = 0
    store.set_state(check.STATE, state)
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT - .5)) is None
    recent = store.get_state(check.RECENT_KEY)
    store.set_state(check.RECENT_KEY, dict(recent, cursor=dict(mjd_hi=2)))
    assert check.check_stream(store, Event(), history=dict(done=True)) is None


def test_failure_keeps_the_count_and_waits(store, monkeypatch):
    sky = [(f"a{i}", NIGHT + i / 300, 10.) for i in range(300)]
    _save(store, sky)
    _service(monkeypatch, sky)
    good = check._listed
    def down(*_a):
        raise httpx.ReadTimeout("down")
    monkeypatch.setattr(check, "_listed", down)
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None
    state = store.get_state(check.STATE)
    assert len(state["job"]["todo"]) == 12 and state["due"] > time.time()
    monkeypatch.setattr(check, "_listed", good)
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None
    store.set_state(check.STATE, dict(state, due=0))
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT))["stored"] == 300


def _locus(number, alerts=2, catalogs=()):
    oid, epoch = str(170000000000000000 + number), 61000.0 + alerts / 10
    return dict(locus_id=f"ANT{number}", ra=10., dec=-20., catalogs=list(catalogs), properties=dict(
        num_alerts=alerts, newest_alert_id=f"lsst:{number}{alerts:02d}", newest_alert_observation_time=epoch,
        survey={"lsst": {"dia_object_id": [oid]}}))


def _points(number, alerts=2):
    """Fink's rows, newest first."""
    return [{"r:diaObjectId": 170000000000000000 + number, "r:diaSourceId": int(f"{number}{k:02d}"),
             "r:midpointMjdTai": 61000.0 + k / 10, "r:band": "r", "r:psfFlux": 100. * k, "r:psfFluxErr": 5.,
             "r:ra": 10., "r:dec": -20., "r:reliability": .9, "r:ssObjectId": None, "r:glint_trail": False}
            for k in range(alerts, 0, -1)]


def test_only_matching_histories_are_used():
    loci = [_locus(101), _locus(102), _locus(103), _locus(104, 4), _locus(105)]
    moving = _points(105)
    moving[0]["r:ssObjectId"] = 77
    replies = {101: _points(101), 102: _points(102)[1:], 103: _points(103, 3), 105: moving}
    asked = []

    def fink(request):
        asked.append(json.loads(request.content)["diaObjectId"].split(","))
        return httpx.Response(200, json=[row for rows in replies.values() for row in rows])

    with httpx.Client(transport=httpx.MockTransport(fink)) as client:
        ready = sparse.fetch_sparse_histories(loci, client)
        # A missing or an extra alert, a Solar System point and a longer history go to ANTARES.
        assert list(ready) == ["ANT101"] and len(asked) == 1 and len(asked[0]) == 4
        assert [alert["mjd"] for alert in ready["ANT101"]] == [61000.1, 61000.2]
        tokens = ant.tokenize_antares_v2_lsst_locus(loci[0], ready["ANT101"])
        assert tokens["n_valid"] == 2 and tokens["raw_photometry"]["dia_source_id"] == ["10101", "10102"]
        many = [_locus(1000 + i) for i in range(230)]
        sparse.fetch_sparse_histories(many, client)
        assert [len(ids) for ids in asked[1:]] == [100, 100, 30]
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(503))) as client:
        assert sparse.fetch_sparse_histories(loci, client) == {}


def test_catalogs_that_the_reader_ignores_need_no_request():
    assert not sparse.has_used_catalog(_locus(1, catalogs=["allwise", "bright_guide_star_cat", "2mass_psc"]))
    assert sparse.has_used_catalog(_locus(1, catalogs=["allwise", "gaia_dr3_gaia_source"]))
    assert sparse.has_used_catalog(dict(locus_id="ANT1"))
    source = Path(ant.__file__).read_text(encoding="utf-8")
    reader = source[source.index("def tokenize_antares_v2_lsst_locus"):source.index("def fetch_and_score_live_antares_locus")]
    # Extend _USED_CATALOGS when the reader learns a new catalog.
    assert reader.count(" in cname") == 5
    assert all(f'"{name}"' in reader for name in sparse._USED_CATALOGS)


@pytest.mark.parametrize("fink_works", [True, False])
def test_scan_page_stores_the_same_objects_with_and_without_fink(store, monkeypatch, fink_works):
    loci = [_locus(201), _locus(202, catalogs=["vsx"]), _locus(203, 5)]
    counts = {f"ANT{n}": k for n, k in ((201, 2), (202, 2), (203, 5))}
    asked = []

    def serve(request):
        path = request.url.path
        if request.method == "POST":
            return httpx.Response(200 if fink_works else 502, json=_points(201) + _points(202))
        asked.append(path.split("/loci")[-1])
        if path.endswith("/loci"):
            return httpx.Response(200, json=dict(meta=dict(count=3), data=loci))
        lid, kind = path.split("/")[-2:]
        if kind == "catalog-matches":
            return httpx.Response(200, json=dict(data=[]))
        return httpx.Response(200, json=dict(data=[dict(alert, type="alert") for alert in map(
            sparse._alert, reversed(_points(int(lid[3:]), counts[lid])))]))

    monkeypatch.setattr(ant, "_checked_antares_data", lambda reply, *_a, **_k: reply.json()["data"])
    real = httpx.Client
    monkeypatch.setattr(ant.httpx, "Client", lambda **_: real(transport=httpx.MockTransport(serve)))
    saved = {}
    monkeypatch.setattr(store, "upsert_alert", lambda **kw: saved.update({kw["dia_object_id"]: kw["raw_photometry"]}))
    page = ant.poll_live_antares_lsst(store, SimpleNamespace(is_v2=True, score_one=lambda _tok: {}), tags=("rubin_all",),
                                      per_tag=60, max_total=60, audit_backfill=True)
    assert page["scored"] == 3 and not page["errors"]
    assert {oid[-3:]: len(phot["mjd"]) for oid, phot in saved.items()} == {"201": 2, "202": 2, "203": 5}
    assert "/ANT203/alerts" in asked and "/ANT202/catalog-matches" in asked
    assert ("/ANT201/alerts" in asked) is not fink_works and ("/ANT201/catalog-matches" in asked) is not fink_works
