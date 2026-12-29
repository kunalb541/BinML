"""Solar System objects: names from ANTARES, light curves from Fink. No external services."""
from contextlib import closing
import json
import threading
import time
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest

from broker import solar_system as solar
from broker.lsst_db import LSSTAlertStore

NIGHT = 61380
NAMES = ("K07RQ0R", "J98Q39Z", "K01X31X")


def _id(name):
    return str(int.from_bytes(name.encode(), "big"))


A, B, C = map(_id, NAMES)


def _point(oid, number, mjd, **changes):
    return {"r:diaSourceId": 170000000000000000 + number, "r:ssObjectId": int(oid), "r:designation": "2007 RQ27",
            "f:sso_name": "Testudo", "r:midpointMjdTai": mjd, "r:band": "r", "r:psfFlux": 5000., "r:psfFluxErr": 50.,
            "r:ra": 150. + number, "r:dec": -5., "r:reliability": 1., "r:glint_trail": False,
            "r:pixelFlags_saturated": False, "r:pixelFlags_offimage": False, **changes}


@pytest.fixture
def world(monkeypatch):
    """`sky` is what ANTARES lists: (IDs, time). `curves` is what Fink holds."""
    with closing(LSSTAlertStore(":memory:")) as store:
        store.set_state(solar.RECENT_KEY, dict(through_mjd=NIGHT + 1.2))
        w = SimpleNamespace(store=store, sky=[([A], NIGHT + .5)], curves={}, asked=[], bad=set(), down=False, png=[])

        def answer(request):
            body = json.loads(request.content)
            if request.url.path.endswith("/statistics"):
                return httpx.Response(200, json=[{"f:is_sso": 3}, {"f:is_sso": 4}, {}])
            names = body["n_or_d"].split(",")
            w.asked.append(names)
            if w.down:
                return httpx.Response(503)
            if w.bad & set(names):
                return httpx.Response(400, json=dict(status="error"))
            return httpx.Response(200, json=[row for name in names for row in w.curves.get(_id(name), ())])

        def listed(_client, piece, ids):
            assert ids == "ss_object_id"
            lo, hi, ra = piece
            assert ra is None
            return [(f"ANT{n}", oids, mjd) for n, (oids, mjd) in enumerate(w.sky) if lo <= mjd < hi]

        real = httpx.Client
        monkeypatch.setattr(solar.httpx, "Client", lambda **_: real(transport=httpx.MockTransport(answer)))
        monkeypatch.setattr(solar, "_listed", listed)
        monkeypatch.setattr(solar, "FIRST_NIGHT", NIGHT - 1)

        def step(wait=True):
            if wait:  # As if every pause were over.
                state = store.get_state(solar.STATE, {})
                for key in ("list_after", "read_after"):
                    state.pop(key, None)
                store.set_state(solar.STATE, state)
                store._exec_write(lambda con: con.execute("UPDATE lsst_solar_system SET due=1 WHERE due IS NOT NULL"))
            return solar.sync_solar_system(store, threading.Event())

        w.step = step
        w.row = lambda oid: dict(store._exec_read(lambda con: con.execute(
            "SELECT * FROM lsst_solar_system WHERE ss_object_id=?", (oid,)).fetchone()))
        w.get = TestClient(_app(store)).get
        yield w


def _app(store):
    app = FastAPI()
    app.include_router(solar.build_solar_router(store))
    return app


def test_an_id_spells_its_designation_and_other_rubin_ids_spell_nothing():
    assert solar.packed_name("21163611744579928") == "K01X31X" and solar.packed_name(_id("CK24A010")) == "CK24A010"
    assert solar.packed_name("313976545432567829") is None and solar.packed_name("171777777777777777") is None


def test_every_point_of_a_listed_object_is_stored_flagged_ones_included(world):
    world.curves[A] = [_point(A, 2, NIGHT + .5, **{"r:glint_trail": True}), _point(A, 1, NIGHT - 40.),
                       _point(A, 1, NIGHT - 40.), _point(A, 3, NIGHT + .4, **{"r:psfFlux": None})]
    assert world.step() == 1
    curve = world.get(f"/api/v1/lsst/solar-system/{A}/lightcurve").json()["photometry"]
    assert curve["mjd"] == [NIGHT - 40., NIGHT + .4, NIGHT + .5] and curve["flagged"] == [False, False, True]
    assert curve["flux_fluxcal"][1] is None and curve["flux_fluxcal"][0] == pytest.approx(5000 * solar.NJY_TO_FLUXCAL, abs=1e-3)
    assert curve["dia_source_id"][0] == "170000000000000001" and curve["ra"] == [151., 153., 152.]
    detail = world.get(f"/api/v1/lsst/solar-system/{A}").json()
    assert detail["name"] == "Testudo (2007 RQ27)" and detail["n_points"] == 3
    assert (detail["ra_deg"], detail["first_mjd"], detail["latest_mjd"]) == (152., NIGHT - 40., NIGHT + .5)
    assert "lc_blob" not in detail and "top_class" not in detail and world.store.count_alerts() == 0
    assert world.step() == 0 and len(world.asked) == 1  # Nothing new, nothing asked.


def test_nights_are_listed_once_and_a_later_detection_reads_the_object_again(world):
    world.sky = [([A], NIGHT + .5), ([A, B], NIGHT - .5)]
    world.curves = {A: [_point(A, 1, NIGHT + .5)], B: [_point(B, 2, NIGHT - .5)]}
    assert world.step() == 2
    summary = solar.solar_summary(world.store)
    assert summary == dict(objects=2, alerts=2, waiting=0, unnamed=0, fink_alerts=7, nights_listed=2,
                           complete_from_mjd=NIGHT - 1, complete_to_mjd=NIGHT + 1)
    world.store.set_state(solar.RECENT_KEY, dict(through_mjd=NIGHT + 2.2))
    world.sky.append(([B], NIGHT + 1.5))
    world.curves[B].append(_point(B, 3, NIGHT + 1.5))
    assert world.step() == 1 and world.asked[-1] == [NAMES[1]]
    assert world.row(B)["n_points"] == 2 and solar.solar_summary(world.store)["nights_listed"] == 3


def test_one_unknown_name_does_not_hold_up_the_others(world):
    world.sky = [([A, B, C], NIGHT + .5)]
    world.curves = {oid: [_point(oid, n, NIGHT + .5)] for n, oid in enumerate((A, B, C))}
    world.bad = {NAMES[1]}
    assert world.step() == 0 and len(world.asked) == 1
    for _ in range(3):
        world.step()
    assert world.row(A)["n_points"] == world.row(C)["n_points"] == 1
    lost = world.row(B)
    assert lost["n_points"] == 0 and lost["failures"] > 1 and lost["due"] > time.time()  # Still waiting, never dropped.
    assert solar.solar_summary(world.store)["waiting"] == 1
    world.bad = set()
    world.step()
    assert world.row(B)["n_points"] == 1 and world.row(B)["due"] is None


def test_an_outage_pauses_the_reading_and_loses_nothing(world):
    world.curves[A], world.down = [_point(A, 1, NIGHT + .5)], True
    world.step()
    assert world.step(wait=False) is None and len(world.asked) == 1
    world.down = False
    assert world.step() == 1 and world.row(A)["n_points"] == 1


def test_a_shorter_answer_never_replaces_a_stored_light_curve(world):
    world.curves[A] = [_point(A, 1, NIGHT + .1), _point(A, 2, NIGHT + .5)]
    assert world.step() == 1
    world.store._exec_write(lambda con: con.execute("UPDATE lsst_solar_system SET due=1"))
    world.curves[A] = world.curves[A][:1]
    world.step()
    row = world.row(A)
    assert row["n_points"] == 2 and row["failures"] > 0 and row["due"] > time.time()


def test_an_object_that_fink_does_not_have_yet_is_asked_for_again_three_times_at_most(world):
    world.curves[A] = [_point(A, 1, NIGHT - 9.)]
    for tries in range(1, 6):
        world.step()
    assert len(world.asked) == 3 and world.row(A)["due"] is None and world.row(A)["n_points"] == 1


def test_the_list_sorts_searches_and_pages(world):
    world.sky = [([A, B, C], NIGHT + .5)]
    world.curves = {A: [_point(A, 1, NIGHT + .5, **{"f:sso_name": "Davidcohn"})],
                    B: [_point(B, n, NIGHT + .5 - n) for n in range(4)], C: [_point(C, 9, NIGHT + .4)]}
    world.step()
    get = lambda query: world.get("/api/v1/lsst/solar-system?" + query).json()
    assert [row["ss_object_id"] for row in get("sort=n_points")["objects"]][0] == B
    assert get("sort=latest_mjd&limit=2")["count"] == 2 and get("limit=2")["total"] == 3
    assert [row["ss_object_id"] for row in get("search=davidc")["objects"]] == [A]
    assert [row["ss_object_id"] for row in get("search=" + C)["objects"]] == [C]
    assert get("search=%25")["total"] == 0
    assert world.get("/api/v1/lsst/solar-system?sort=name").status_code == 422
    for path in ("", "/lightcurve", "/photometry.csv", "/cutout"):
        assert world.get("/api/v1/lsst/solar-system/123" + path).status_code == 404
    lines = world.get(f"/api/v1/lsst/solar-system/{B}/photometry.csv").text.splitlines()
    assert lines[0].startswith("ss_object_id,mjd,band,flux_fluxcal") and len(lines) == 5


def test_images_are_only_served_for_stored_detections(world, monkeypatch):
    world.curves[A] = [_point(A, 1, NIGHT + .1), _point(A, 2, NIGHT + .5)]
    world.step()
    asked = []

    def post(_self, path, **params):
        asked.append((path, params["diaSourceId"], params["kind"]))
        return SimpleNamespace(status_code=200, content=b"\x89PNG\r\n\x1a\nimage")

    monkeypatch.setattr(solar.RubinStamps, "_post", post)
    url = f"/api/v1/lsst/solar-system/{A}/cutout"
    newest = world.get(url)
    assert newest.status_code == 200 and newest.headers["X-DiaSourceId"] == "170000000000000002"
    older = world.get(url + "?kind=difference&dia_source_id=170000000000000001")
    assert older.headers["X-Mjd-Tai"] == str(NIGHT + .1) and asked[-1] == ("cutouts", "170000000000000001", "Difference")
    assert world.get(url + "?dia_source_id=170000000000000009").status_code == 404 and len(asked) == 2


def test_an_outage_of_one_service_does_not_stop_the_other(world, monkeypatch):
    world.down = True
    world.step()
    world.down, listed = False, solar._listed

    def broken(*_):
        raise httpx.ReadTimeout("down")

    monkeypatch.setattr(solar, "_listed", broken)
    world.store.set_state(solar.RECENT_KEY, dict(through_mjd=NIGHT + 2.2))
    world.curves[A] = [_point(A, 1, NIGHT + .5)]
    assert world.step() == 1  # Fink is read although ANTARES is down.
    state = world.store.get_state(solar.STATE)
    assert state["list_after"] > time.time() and state["newest"] == NIGHT and len(state["job"]["todo"]) == 12
    monkeypatch.setattr(solar, "_listed", listed)
    world.step()
    assert world.store.get_state(solar.STATE)["newest"] == NIGHT + 1


def test_every_cycle_gets_further_however_little_time_it_has(world, monkeypatch):
    monkeypatch.setattr(solar, "SECONDS", 0)
    world.sky = [([A], NIGHT + .1)]
    world.curves[A] = [_point(A, 1, NIGHT + .1)]
    assert world.step() == 1 and len(world.store.get_state(solar.STATE)["job"]["todo"]) == 9


def test_a_listed_object_without_a_readable_id_is_counted_and_blocks_nothing(world, monkeypatch):
    listed = solar._listed
    monkeypatch.setattr(solar, "_listed", lambda client, piece, ids: listed(client, piece, ids) + (
        [(None, [], 0.)] if piece[0] == NIGHT else []))
    world.curves[A] = [_point(A, 1, NIGHT + .5)]
    assert world.step() == 1 and solar.solar_summary(world.store)["unnamed"] == 1
    assert world.store.get_state(solar.STATE)["oldest"] == NIGHT - 1
