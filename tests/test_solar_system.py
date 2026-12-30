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

from broker import solar_system as solar, stream_check as check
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
        w = SimpleNamespace(store=store, sky=[([A], NIGHT + .5)], curves={}, asked=[], bad=set(), down=False)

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
            lo, hi, ra, _failures = piece
            assert ra is None
            return [(f"ANT{n}", oids, mjd, True, 0) for n, (oids, mjd) in enumerate(w.sky) if lo <= mjd < hi]

        w.answer = answer
        real = httpx.Client
        monkeypatch.setattr(solar.httpx, "Client", lambda **options: real(transport=httpx.MockTransport(lambda request: w.answer(request)), **options))
        monkeypatch.setattr(check, "_listed", listed)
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
    assert summary == dict(objects=2, alerts=2, waiting=0, behind=0, unreadable=0, fink_alerts=7, nights_listed=2,
                           complete_from_mjd=NIGHT - 1, complete_to_mjd=NIGHT + 1)
    world.store.set_state(solar.RECENT_KEY, dict(through_mjd=NIGHT + 2.2))
    world.sky.append(([B], NIGHT + 1.5))
    world.curves[B].append(_point(B, 3, NIGHT + 1.5))
    assert world.step() == 1 and world.asked[-1] == [NAMES[1]]
    assert world.row(B)["n_points"] == 2 and solar.solar_summary(world.store)["nights_listed"] == 3


def _list(world, *ids, mjd=NIGHT + .5):
    solar._enqueue(world.store, [("ANT", list(ids), mjd, True, 0)])


def _fetch(world, seconds=40.):
    """One reading step on its own, with the state that it leaves for the next one."""
    state = world.store.get_state(solar.STATE, {})
    with solar.httpx.Client() as client:
        count = solar._fetch_due(world.store, state, client, threading.Event(), time.monotonic() + seconds)
    world.store.set_state(solar.STATE, state)
    return count


def test_one_unknown_name_is_found_and_does_not_hold_up_the_others(world):
    many = [_id(f"K{n:06d}") for n in range(40)]
    world.curves = {oid: [_point(oid, n, NIGHT + .5)] for n, oid in enumerate(many)}
    world.bad = {"K000013"}
    _list(world, *many)
    assert _fetch(world) == 39
    lost = world.row(many[13])
    assert lost["n_points"] == 0 and lost["failures"] == 1 and lost["due"] > time.time()  # Still waiting, never dropped.
    assert [world.row(oid)["failures"] for oid in many].count(0) == 39 and len(world.asked) < 20
    assert solar.solar_summary(world.store)["waiting"] == 1
    # It is asked for alone from now on, also after it was listed again. It keeps its place in the queue then.
    _list(world, many[13], *many[:3], mjd=NIGHT + .6)
    world.asked.clear()
    assert _fetch(world) == 3 and sorted(map(len, world.asked)) == [1, 3]
    world.bad, world.curves[many[13]] = set(), [_point(many[13], 99, NIGHT + .6)]
    world.step()
    assert world.row(many[13])["n_points"] == 1 and world.row(many[13])["due"] is None


def test_new_objects_cannot_keep_a_retry_waiting_nor_the_reverse(world):
    class Once:
        """Lets one request through and then stops the step."""
        done = False

        def is_set(self):
            self.done, before = True, self.done
            return before

    fresh = [_id(f"J{n:06d}") for n in range(8)]
    world.curves = {oid: [_point(oid, 1, NIGHT + .5)] for oid in (A, *fresh)}
    _list(world, A)
    world.store._exec_write(lambda con: con.execute("UPDATE lsst_solar_system SET due=1, refused=1"))
    state, order = {}, []
    with solar.httpx.Client() as client:
        for oid in fresh:
            _list(world, oid)  # One new object arrives before every request.
            solar._fetch_due(world.store, state, client, Once(), time.monotonic() + 40)
            order.append(world.row(A)["n_points"])
    assert order[1] == 1 and len(world.asked) == 8
    retries = [_id(f"K{n:06d}") for n in range(9)]  # Many retries that never succeed, and new objects.
    _list(world, *retries, *fresh, mjd=NIGHT + .7)
    world.store._exec_write(lambda con: con.execute("UPDATE lsst_solar_system SET due=1, refused=1 WHERE n_points=0"))
    world.asked.clear()
    with solar.httpx.Client() as client:
        for _ in range(2):
            solar._fetch_due(world.store, state, client, Once(), time.monotonic() + 40)
    assert sorted(map(len, world.asked)) == [1, 8]


def test_an_outage_pauses_the_reading_and_blames_no_object(world):
    world.sky, world.down = [([A, B, C], NIGHT + .5)], True
    world.curves = {oid: [_point(oid, 1, NIGHT + .5)] for oid in (A, B, C)}
    world.step()
    assert world.step(wait=False) is None and list(map(len, world.asked)) == [3, 1]  # A smaller request failed too.
    assert [world.row(oid)["failures"] for oid in (A, B, C)] == [0, 0, 0]
    world.down = False
    assert world.step() == 3


def test_a_request_that_is_too_large_is_tried_again_in_halves(world):
    many = [_id(f"K{n:06d}") for n in range(20)]
    world.curves = {oid: [_point(oid, n, NIGHT + .5)] for n, oid in enumerate(many)}
    answer, sizes = world.answer, []

    def slow(request):
        names = json.loads(request.content)["n_or_d"].split(",")
        sizes.append(len(names))
        if len(names) > 6:
            raise httpx.ReadTimeout("slow")
        return answer(request)

    world.answer = slow
    _list(world, *many)
    for _ in range(9):
        _fetch(world)
    assert sizes[:3] == [20, 10, 5] and solar.solar_summary(world.store) | dict(objects=20, waiting=0) == solar.solar_summary(world.store)
    # Objects with long light curves share a request with fewer others.
    world.store._exec_write(lambda con: con.execute("UPDATE lsst_solar_system SET due=1, n_points=4000"))
    assert len(solar._next_batch(world.store, {})) == 2
    world.store._exec_write(lambda con: con.execute("UPDATE lsst_solar_system SET n_points=20000"))
    assert len(solar._next_batch(world.store, {})) == 1


def test_an_outdated_answer_never_removes_or_empties_a_point(world):
    world.curves[A] = [_point(A, 1, NIGHT - 1.), _point(A, 2, NIGHT + .1)]
    _list(world, A, mjd=NIGHT + .1)
    assert _fetch(world) == 1
    # Fink answers a newer sighting with as many points as before, but old ones, and one of them without its flux.
    world.curves[A] = [_point(A, 3, NIGHT - 2.), _point(A, 1, NIGHT - 1., **{"r:psfFlux": None, "r:reliability": .5})]
    _list(world, A)
    for tries in (1, 2, 0):
        assert _fetch(world) == 1 and world.row(A)["failures"] == tries
        world.store._exec_write(lambda con: con.execute("UPDATE lsst_solar_system SET due=1 WHERE due IS NOT NULL"))
    curve = solar._stored_curve(world.store, A)
    assert curve["mjd"] == [NIGHT - 2., NIGHT - 1., NIGHT + .1] and None not in curve["flux_fluxcal"]
    assert curve["reliability"] == [1., .5, 1.]  # A newer value of a stored point counts.
    row = world.row(A)
    assert row["latest_mjd"] == NIGHT + .1 and row["n_points"] == 3 and row["due"] is None
    summary = solar.solar_summary(world.store)
    assert summary["behind"] == 1 and summary["waiting"] == 0  # Given up for now, but not silently.
    world.curves[A] = [_point(A, 4, NIGHT + .8)]
    _list(world, A, mjd=NIGHT + .8)
    assert _fetch(world) == 1 and world.row(A)["n_points"] == 4 and solar.solar_summary(world.store)["behind"] == 0


def test_a_known_object_without_an_answer_keeps_its_light_curve_and_its_place_in_the_queue(world):
    world.curves[A] = [_point(A, 1, NIGHT + .1)]
    _list(world, A, mjd=NIGHT + .1)
    assert _fetch(world) == 1
    del world.curves[A]
    _list(world, A)
    assert _fetch(world) == 0
    row = world.row(A)
    assert row["n_points"] == 1 and row["failures"] == 1 and row["due"] > time.time()


@pytest.mark.parametrize("listing, counting, reading", [
    (22, 14, 20), (4, 14, 20), (22, 1, 12), (9, 19, 12), (100, 100, 100), (.5, .5, .5), (6, 2, 14)])
def test_no_service_uses_the_time_of_the_other_or_of_the_next_step(world, monkeypatch, listing, counting, reading):
    clock, answer = [1000.], world.answer
    monkeypatch.setattr(solar.time, "monotonic", lambda: clock[0])

    def spend(request, seconds):
        left = min(request.extensions["timeout"].values())
        clock[0] += min(seconds, left)
        if seconds > left:
            raise httpx.ReadTimeout("too slow", request=request)

    def timed(request):
        spend(request, counting if request.url.path.endswith("/statistics") else reading)
        return answer(request)

    def listed(client, piece, *_):
        if round(piece[0] * 12) % 3 == 0:  # Three pieces are read at the same time.
            client.get("https://antares.test/listing")
        return []

    world.answer = lambda request: (spend(request, listing) or httpx.Response(200)) if "listing" in request.url.path else timed(request)
    monkeypatch.setattr(check, "_listed", listed)
    world.curves = {oid: [_point(oid, 1, NIGHT + .5)] for oid in (A, B, C)}
    _list(world, A, B, C)
    for _ in range(6):
        before = clock[0]
        world.step()
        assert clock[0] - before <= solar.SECONDS + 1e-6
    assert (solar.solar_summary(world.store)["objects"] == 3) == (reading <= solar.SECONDS / 2)


def test_an_object_that_fink_does_not_have_yet_is_asked_for_again_three_times_at_most(world):
    world.curves[A] = [_point(A, 1, NIGHT - 9.)]
    for tries in range(1, 6):
        world.step()
    assert len(world.asked) == 3 and world.row(A)["due"] is None and world.row(A)["n_points"] == 1
    assert solar.solar_summary(world.store)["behind"] == 1


def test_the_queue_and_the_counts_use_their_indexes(world):
    plans = {"idx_solar_alone": "SELECT ss_object_id FROM lsst_solar_system WHERE due <= 5 AND refused = 1 ORDER BY due, ss_object_id LIMIT 1",
             "idx_solar_due": "SELECT ss_object_id FROM lsst_solar_system WHERE due <= 5 AND refused = 0 ORDER BY due, ss_object_id LIMIT 20",
             "idx_solar_behind": "SELECT count(*) FROM lsst_solar_system INDEXED BY idx_solar_behind WHERE due IS NULL AND n_points > 0 AND latest_mjd < seen_mjd - 0.001"}
    for index, query in plans.items():
        plan = world.store._exec_read(lambda con: " ".join(row[3] for row in con.execute("EXPLAIN QUERY PLAN " + query)))
        assert index in plan, plan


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
    world.down, listed = False, check._listed

    def broken(*_):
        raise httpx.ReadTimeout("down")

    monkeypatch.setattr(check, "_listed", broken)
    world.store.set_state(solar.RECENT_KEY, dict(through_mjd=NIGHT + 2.2))
    world.curves[A] = [_point(A, 1, NIGHT + .5)]
    assert world.step() == 1  # Fink is read although ANTARES is down.
    state = world.store.get_state(solar.STATE)
    assert state["list_after"] > time.time() and state["newest"] == NIGHT and len(state["job"]["todo"]) == 12
    monkeypatch.setattr(check, "_listed", listed)
    world.step()
    assert world.store.get_state(solar.STATE)["newest"] == NIGHT + 1


def test_unreadable_ids_are_counted_and_hide_neither_the_night_nor_their_neighbours(world, monkeypatch):
    listed = check._listed
    monkeypatch.setattr(check, "_listed", lambda client, piece, *rest: listed(client, piece, *rest) + (
        [(None, [], 0., True, 3), ("ANT9", [B], NIGHT + .01, True, 1)] if piece[0] == NIGHT else []))
    world.curves = {A: [_point(A, 1, NIGHT + .5)], B: [_point(B, 2, NIGHT + .01)]}
    assert world.step() == 2 and solar.solar_summary(world.store)["unreadable"] == 4
    assert world.store.get_state(solar.STATE)["oldest"] == NIGHT - 1


def test_a_list_that_always_fails_does_not_hold_up_the_other_nights(world, monkeypatch):
    listed, broken = check._listed, NIGHT + .3

    def fails_there(client, piece, *rest):
        if piece[0] <= broken < piece[1] and (piece[2] is None or piece[2][0] <= 10. < piece[2][1]):
            raise httpx.ReadTimeout("always")
        return listed(client, [*piece[:2], None, 0], *rest)

    monkeypatch.setattr(check, "_listed", fails_there)
    world.sky = [([A], NIGHT + .5), ([B], NIGHT - .5)]
    world.curves = {A: [_point(A, 1, NIGHT + .5)], B: [_point(B, 2, NIGHT - .5)]}
    for _ in range(60):
        world.step()
    summary = solar.solar_summary(world.store)
    assert summary["objects"] == 2 and summary["unreadable"] == 1 and summary["nights_listed"] == 2


def test_a_new_sighting_does_not_send_a_waiting_object_to_the_back_of_the_queue(world):
    _list(world, A, mjd=NIGHT + .1)
    world.store._exec_write(lambda con: con.execute("UPDATE lsst_solar_system SET due=1"))
    _list(world, B)
    _list(world, A)
    assert world.row(A)["due"] == 1 and world.row(A)["seen_mjd"] == NIGHT + .5
    assert solar._next_batch(world.store, {"batch": 1, "alone": True})[0]["ss_object_id"] == A


def test_an_object_that_is_only_missing_from_an_answer_is_not_asked_for_alone(world):
    world.curves = {A: [_point(A, 1, NIGHT + .5)]}
    _list(world, A, B, C)
    assert _fetch(world) == 1 and world.row(B)["failures"] == 1 and world.row(B)["refused"] == 0
    world.asked.clear()
    world.step()
    assert list(map(len, world.asked)) == [2]


def test_a_name_that_breaks_the_service_is_found_by_the_second_step(world):
    many = [_id(f"K{n:06d}") for n in range(20)]
    world.curves = {oid: [_point(oid, n, NIGHT + .5)] for n, oid in enumerate(many)}
    answer = world.answer
    world.answer = lambda request: (httpx.Response(500) if b"K000000" in request.content else answer(request))
    _list(world, *many)
    for expected in (0, 0, 19):  # Halved. Failed alone, and waits. Then the others are read.
        world.store.set_state(solar.STATE, dict(world.store.get_state(solar.STATE, {}), read_after=0))
        world.step(wait=False)
        assert solar.solar_summary(world.store)["objects"] == expected
    assert [world.row(oid)["failures"] for oid in many] == [1] + [0] * 19


def test_an_unreadable_light_curve_is_read_again_and_holds_up_nobody(world):
    world.curves = {oid: [_point(oid, 1, NIGHT + .1)] for oid in (A, B)}
    _list(world, A, B, mjd=NIGHT + .1)
    assert _fetch(world) == 2
    world.store._exec_write(lambda con: con.execute("UPDATE lsst_solar_system SET lc_blob=x'00' WHERE ss_object_id=?", (A,)))
    assert world.get(f"/api/v1/lsst/solar-system/{A}/lightcurve").status_code == 404
    for oid in (A, B):
        world.curves[oid].append(_point(oid, 2, NIGHT + .5))
    _list(world, A, B)
    assert _fetch(world) == 2 and world.row(A)["n_points"] == world.row(B)["n_points"] == 2


def test_a_long_light_curve_can_be_stored_and_read(world):
    place = {"r:ra": 150.123456789012, "r:dec": -5.123456789012, "r:reliability": .987654321}
    world.curves[A] = [_point(A, n, NIGHT - n / 10.123 + .5, **place) for n in range(9500)]
    assert world.step() == 1
    curve = solar._stored_curve(world.store, A)
    assert len(curve["mjd"]) == 9500 and len(json.dumps(curve)) > 1_048_576


def test_a_name_and_a_flag_survive_an_answer_without_them(world):
    world.curves[A] = [_point(A, 1, NIGHT + .1, **{"f:sso_name": None}), _point(A, 2, NIGHT + .1, **{"r:glint_trail": True})]
    _list(world, A, mjd=NIGHT + .1)
    assert _fetch(world) == 1 and world.row(A)["name"] == "Testudo (2007 RQ27)"
    bare = {"f:sso_name": None, "r:glint_trail": None, "r:pixelFlags_saturated": None, "r:pixelFlags_offimage": None}
    world.curves[A] = [_point(A, 2, NIGHT + .1, **bare), _point(A, 3, NIGHT + .5, **bare)]
    _list(world, A)
    assert _fetch(world) == 1 and world.row(A)["name"] == "Testudo (2007 RQ27)"
    assert solar._stored_curve(world.store, A)["flagged"] == [False, True, None]
    # A name that was only spelled from the ID gives way to the designation.
    world.curves[B] = [_point(B, 4, NIGHT + .1, **{"f:sso_name": None, "r:designation": None})]
    _list(world, B, mjd=NIGHT + .1)
    assert _fetch(world) == 1 and world.row(B)["name"] == NAMES[1]
    world.curves[B] = [_point(B, 5, NIGHT + .5, **{"f:sso_name": None})]
    _list(world, B)
    assert _fetch(world) == 1 and world.row(B)["name"] == "2007 RQ27"
