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


@pytest.fixture(autouse=True)
def fink_is_up(monkeypatch):
    monkeypatch.setattr(sparse, "_rests_until", 0.)  # A failure in one test must not reach the next one.


def _oid(number):
    return str(170000000000000000 + number)


def _save(db, rows, ids=_oid):
    text = ("top_class_sky", "top_class_pl", "probs_sky_json", "probs_pl_json", "superclass_sky_json",
            "conformal_set_sky_json", "conformal_set_pl_json", "updated_at")
    db._exec_write(lambda c: c.executemany(
        f"INSERT OR REPLACE INTO lsst_alerts(dia_object_id,latest_mjd,ra_deg,top_prob_sky,top_prob_pl,{','.join(text)}) "
        f"VALUES(?,?,?,0,0,{','.join(['?'] * len(text))})",
        [(ids(n), mjd, ra, *[""] * len(text)) for n, mjd, ra in rows]))


class Service:
    """ANTARES for (number, time, right ascension) rows: filters, sorts, pages and counts to 10,000."""

    def __init__(self, monkeypatch, sky, rows=None):
        self.sky, self.asked, self.rows, self.before = sky, [], rows or {}, lambda _params: None
        real = httpx.Client
        monkeypatch.setattr(check.httpx, "Client", lambda **_: real(transport=httpx.MockTransport(lambda request: self.answer(request))))

    def row(self, number, mjd):
        return self.rows.get(number) or dict(locus=dict(locus_id=f"ANT{number}", properties=dict(
            newest_alert_observation_time=mjd, survey={"lsst": {"dia_object_id": [_oid(number)]}})))

    def answer(self, request):
        if request.method == "POST":
            return httpx.Response(200, json=[{"f:objects": len(self.sky), "f:alerts": len(self.sky) + 5}])
        params = request.url.params
        self.asked.append(params)
        self.before(params)
        must = json.loads(params["elasticsearch_query"])["query"]["bool"]["must"]
        ranges = {key: limits for clause in must for key, limits in clause.get("range", {}).items()}
        time_, ra = ranges["properties.newest_alert_observation_time"], ranges.get("ra", {})
        found = sorted((f"ANT{n}", n, mjd) for n, mjd, r in self.sky if time_["gte"] <= mjd < time_["lt"]
                       and ra.get("gte", 0) <= r < ra.get("lt", 361))
        assert params["sort"] == "locus_id" and {"exists": {"field": "properties.survey.lsst.dia_object_id"}} in must
        start, limit = int(params["offset"]), int(params["limit"])
        assert start + limit <= 10000
        return httpx.Response(200, json=dict(meta=dict(count=min(10000, len(found))),
                                             data=[self.row(n, mjd) for _, n, mjd in found[start:start + limit]]))


def _night(store, history=None):
    """Check until the night is finished, whatever the time between two cycles."""
    for _ in range(400):
        _time_passes(store)
        record = check.check_stream(store, Event(), history=history or dict(mjd_hi=NIGHT))
        if record:
            return record
    raise AssertionError("The night was never finished")


def _time_passes(store):
    """The pause between two nights is over, and the recovery queue has asked for every object once."""
    store._exec_write(lambda c: c.execute("UPDATE lsst_locus_retry SET attempts=attempts+1, due=due+600"))
    state = store.get_state(check.STATE, {})
    for record in state.get("nights", {}).values():
        if "again" in record:
            record["again"] = 0
    store.set_state(check.STATE, dict(state, due=0))


def _queue(store):
    return {row[0] for row in store._exec_read(lambda c: c.execute("SELECT locus_id FROM lsst_locus_retry").fetchall())}


def _numbers(record):
    return tuple(record[key] for key in ("listed", "stored", "missing", "older"))


def test_other_objects_cannot_hide_lost_ones(store, monkeypatch):
    # As many stored objects as listed ones, in the same place at the same time, but none of them is listed.
    sky = [(n, NIGHT + .2, 100.) for n in range(100)]
    _save(store, [(n + 1000, mjd, ra) for n, mjd, ra in sky])
    Service(monkeypatch, sky)
    assert _numbers(_night(store)) == (100, 0, 100, 0)
    summary = check.stream_summary(store)
    assert summary["missing"] == 100 and summary["rereading"] and _queue(store) == {f"ANT{n}" for n in range(100)}
    assert "ANT" not in json.dumps(summary) and "complete" not in json.dumps(summary)


def test_one_lost_object_in_a_crowded_night_is_named_fetched_and_checked_again(store, monkeypatch):
    # One exposure with more objects than ANTARES counts, and a quiet part of the night.
    sky = [(n, NIGHT + .2, 100 + n / 4000) for n in range(12000)]
    sky += [(20000 + n, NIGHT + .3 + n / 1e5, 50.) for n in range(400)]
    _save(store, [row for row in sky if row[0] != 7777])
    service = Service(monkeypatch, sky)
    record = _night(store)
    assert _numbers(record) == (12400, 12399, 1, 0) and record["rereads"] == 1 and record["fink_alerts"] == 12405
    assert _queue(store) == {"ANT7777"} and check.stream_summary(store)["nights"][0]["night"] == "2025-11-21"
    # The recovery queue gets time to fetch it.
    asked = len(service.asked)
    state = store.get_state(check.STATE)
    record = state["nights"][str(NIGHT)]
    assert min(state["due"], record["again"]) > time.time() + check.PAUSE - 60
    # Neither before the pause is over nor before the queue has reached the object, however long that takes.
    for due, again in ((state["due"], record["again"]), (0, record["again"]), (0, 0)):
        store.set_state(check.STATE, dict(state, due=due, nights={**state["nights"], str(NIGHT): dict(record, again=again)}))
        assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None and len(service.asked) == asked
    summary = check.stream_summary(store)
    assert summary["rereading"] and summary["confirmed_missing"] == 0 and "queued" not in summary["nights"][0]
    _save(store, [row for row in sky if row[0] == 7777])
    assert _numbers(_night(store)) == (12400, 12400, 0, 0)
    summary = check.stream_summary(store)
    assert summary["missing"] == 0 and not summary["rereading"] and summary["nights_checked"] == 1


def test_many_lost_objects_go_back_to_the_scan(store, monkeypatch):
    sky = [(n, NIGHT + .3 + n / 1e5, 50.) for n in range(3000)]
    lost = sky[1000:1600]
    _save(store, [row for row in sky if row not in lost])
    Service(monkeypatch, sky)
    assert _numbers(_night(store)) == (3000, 2400, 600, 0) and not _queue(store)
    # The scan receives the part with the loss, and the completed interval does not move.
    history = dict(mjd_hi=NIGHT)
    _time_passes(store)
    assert check.check_stream(store, Event(), history=history) is None
    recent = sync._recent_window(store, NIGHT + 1.2, NIGHT + 1.2)
    part, = recent["gaps"]
    assert part["mjd_lo"] <= lost[0][1] and lost[-1][1] < part["mjd_hi"] and part["mjd_hi"] - part["mjd_lo"] < .2
    asked = []

    def poll(*_a, mjd_lo, mjd_hi, **_k):
        asked.append((mjd_lo, mjd_hi))
        return dict(by_tag={"rubin_all": 60}, es_total_hits=400, next_offset=400, reached_end=len(asked) > 1, scored=60, errors=0)

    monkeypatch.setattr(sync, "poll_live_antares_lsst", poll)
    store.set_state(sync.CURSOR, dict(done=True))
    for still_unread in (True, True, False):  # Two pages, and once more because they held something new.
        assert store.get_state(sync.RECENT_KEY)["gaps"] and check.check_stream(store, Event(), history=history) is None
        sync._scan_page(store, SimpleNamespace(), Event(), 0, dict(errors=0, antares_head_errors=0),
                        store.get_state(sync.RECENT_KEY), NIGHT + 1.2)
        assert bool(store.get_state(sync.RECENT_KEY)["gaps"]) is still_unread
    assert asked == [(part["mjd_lo"], part["mjd_hi"])] * 3
    _save(store, lost)
    assert store.get_state(sync.RECENT_KEY)["through_mjd"] == NIGHT + 1.2
    record = check.check_stream(store, Event(), history=history)
    assert _numbers(record) == (3000, 3000, 0, 0) and record["rereads"] == 1


def test_stored_objects_with_a_newer_alert_are_fetched_too(store, monkeypatch):
    sky = [(n, NIGHT + .5, 10.) for n in range(20)]
    _save(store, [(n, mjd - (.1 if n < 3 else 0), ra) for n, mjd, ra in sky])
    Service(monkeypatch, sky)
    assert _numbers(_night(store)) == (20, 20, 0, 3) and _queue(store) == {"ANT0", "ANT1", "ANT2"}


def test_unusual_rows_are_counted_and_never_taken_for_stored_objects(store, monkeypatch):
    def row(lid, ids):
        return dict(locus_id=lid, properties=dict(newest_alert_observation_time=NIGHT + .5,
                                                  survey={"lsst": {"dia_object_id": ids}}))
    sky = [(n, NIGHT + .5, 10.) for n in range(5)]
    Service(monkeypatch, sky, rows={
        0: row("ANT0", [_oid(0), _oid(90)]),  # Two objects at one place. The second is lost.
        1: row("ANT1", [170000000000000001.5]),  # No exact ID.
        2: row("ANT2", [int(_oid(2))]),
        3: row("ANT3", [_oid(3)])})
    _save(store, [sky[0], sky[1], sky[2], sky[4]])
    _save(store, [sky[3]], ids=lambda n: f"ANT{n}")  # Stored under its ANTARES ID.
    record = _night(store)
    assert _numbers(record) == (5, 4, 1, 0) and record["unreadable"] == 1 and _queue(store) == {"ANT0", "ANT1"}
    assert check.stream_summary(store)["unreadable"] == 1


def _row(lid, ids, when=NIGHT + .02):
    return dict(locus_id=lid, properties=dict(newest_alert_observation_time=when, survey={"lsst": {"dia_object_id": ids}}))


def test_an_unreadable_value_does_not_hide_the_ids_next_to_it(store, monkeypatch):
    sky = [(n, NIGHT + .02, 10.) for n in range(4)]
    Service(monkeypatch, sky, rows={
        0: _row("ANT0", [_oid(0), 170000000000000001.5, _oid(1)]),  # Two lost objects beside an unreadable ID.
        1: _row(None, [_oid(2)]),  # A lost object in a row without an ANTARES ID.
        2: _row("ANT2", [_oid(3)], when=None),
        3: "no record"})
    _save(store, [(3, NIGHT + .02, 10.)])
    record = _night(store)
    assert _numbers(record) == (4, 1, 3, 0) and _queue(store) == {"ANT0", "ANT2"}
    assert record["unreadable"] == 6  # One ID, one ANTARES ID, one time, and all three of the last row.


@pytest.mark.parametrize("seconds", [45., 0])  # 0: three pieces per cycle, so the night is resumed three times.
@pytest.mark.parametrize("saved", [True, False])
def test_an_id_in_several_rows_counts_once_a_night(store, monkeypatch, seconds, saved):
    monkeypatch.setattr(check, "SECONDS", seconds)
    sky = [(1, NIGHT + .02, 45.), (2, NIGHT + .82, 45.), (3, NIGHT + .5, 45.)]
    Service(monkeypatch, sky, rows={1: _row("ANT1", [_oid(1), _oid(1)]), 2: _row("ANT2", [_oid(1)], NIGHT + .82)})
    _save(store, [(3, NIGHT + .5, 45.)] + [(1, NIGHT + .82, 45.)] * saved)
    record = _night(store)
    assert _numbers(record) == ((2, 2, 0, 0) if saved else (2, 1, 1, 0)) and record["unreadable"] == 0
    assert _queue(store) == (set() if saved else {"ANT1", "ANT2"})  # Each row holds a part of the alerts.
    assert store.get_state(check.SEEN) is None  # Nothing is left over for the next night.
    if not saved:
        _save(store, [(1, NIGHT + .82, 45.)])
        assert _numbers(_night(store)) == (2, 2, 0, 0)


def test_the_status_page_never_reads_the_list_of_ids(store, monkeypatch):
    monkeypatch.setattr(check, "SECONDS", 0)
    Service(monkeypatch, [(n, NIGHT + .02, 10.) for n in range(50)])
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None
    assert len(check._seen(store)) == 50 and "1700000000000000" not in json.dumps(store.get_state(check.STATE))


def test_objects_that_move_while_they_are_read_do_not_hide_a_loss(store, monkeypatch):
    sky = sorted(((n, NIGHT + .2 + n / 1e5, 10.) for n in range(2500)), key=lambda row: f"ANT{row[0]}")
    # The first row is observed again while the night is read. The rows behind it move up.
    lost = sky[1000]
    _save(store, [row for row in sky if row != lost])
    service = Service(monkeypatch, sky)

    def observed_again(params):
        assert params["offset"] == "0"  # No row can slip from one page to another.
        if params["limit"] == "1000" and len(service.sky) == 2500:
            service.sky = [row for row in sky if row != sky[0]]
    service.before = observed_again
    assert _numbers(_night(store)) == (2499, 2498, 1, 0) and _queue(store) == {f"ANT{lost[0]}"}


def test_a_sync_cycle_checks_a_finished_night(store, monkeypatch):
    sky = [(n, NIGHT + .2, 10.) for n in range(30)]
    _save(store, sky[1:])
    Service(monkeypatch, sky)
    nothing = dict(scored=0, errors=0)
    monkeypatch.setattr(sync, "poll_live_antares_lsst", lambda *_a, **_k: dict(nothing, newest_mjd_seen=None))
    monkeypatch.setattr(sync, "poll_live_fink_lsst", lambda *_a, **_k: nothing)
    monkeypatch.setattr(sync, "enrich_batch_sync", lambda *_a, **_k: nothing)
    monkeypatch.setattr(sync, "retry_one", lambda *_a, **_k: None)
    store.set_state(sync.CURSOR, dict(mjd_lo=sync.MIN_MJD, mjd_hi=NIGHT, offset=0, done=True))
    monkeypatch.setattr(sync, "sync_solar_system", lambda *_a: 7)
    cycle = sync.sync_once(store, SimpleNamespace(), None, Event(), 0)
    assert _numbers(cycle["stream_check"]) == (30, 29, 1, 0) and cycle["errors"] == 0 and _queue(store) == {"ANT0"}
    assert cycle["solar_system"] == 7


def test_lasting_loss_is_reported_and_not_read_forever(store, monkeypatch):
    Service(monkeypatch, [(n, NIGHT + .2, 10.) for n in range(300)])
    nights = {str(n): dict(listed=0, stored=0, missing=0, older=0) for n in range(check.FIRST_NIGHT, NIGHT)}
    store.set_state(check.STATE, dict(nights=nights))
    rereads = 0
    for _ in range(8):
        _time_passes(store)
        check.check_stream(store, Event(), history=dict(done=True))
        recent = store.get_state(check.RECENT_KEY)
        if recent.pop("gaps", None):  # The scan reads them and finds nothing.
            store.set_state(check.RECENT_KEY, recent)
            rereads += 1
    assert rereads == check.MAX_REREADS
    summary = check.stream_summary(store)
    assert summary["missing"] == summary["confirmed_missing"] == 300 and summary["stored"] == 0 and not summary["rereading"]


def test_a_repair_that_never_ends_does_not_hold_up_other_nights(store, monkeypatch):
    """Two nights with many lost objects. The scan never gets to them, and the nights after them are still checked."""
    sky = [(n + 1000 * night, NIGHT + night + .2, 10.) for night in range(4) for n in range(300)]
    _save(store, [row for row in sky if row[1] >= NIGHT + 2])
    Service(monkeypatch, sky)
    store.set_state(check.RECENT_KEY, dict(through_mjd=NIGHT + 4.2, cursor=None))
    found = [_night(store) for _ in range(4)]
    assert [_numbers(record) for record in found] == [(300, 300, 0, 0)] * 2 + [(300, 0, 300, 0)] * 2
    gaps = store.get_state(check.RECENT_KEY)["gaps"]
    summary = check.stream_summary(store)
    assert [gap["night"] for gap in gaps] == [NIGHT, NIGHT + 1] and summary["rereading"]
    assert summary["missing"] == 600 and summary["confirmed_missing"] == 0  # Not before they were read again.
    _time_passes(store)
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None  # Nothing else to do.
    # A later night comes in between. Then one repair is read, then the other.
    store.set_state(check.RECENT_KEY, dict(through_mjd=NIGHT + 5.2, cursor=None, gaps=gaps))
    assert _night(store)["listed"] == 0
    for night in (0, 1):
        _save(store, [row for row in sky if row[1] == NIGHT + night + .2])
        recent = store.get_state(check.RECENT_KEY)
        store.set_state(check.RECENT_KEY, dict(recent, gaps=[gap for gap in recent["gaps"] if gap["night"] != NIGHT + night]))
        record = _night(store)
        assert _numbers(record) == (300, 300, 0, 0) and record["rereads"] == 1
    summary = check.stream_summary(store)
    assert summary["missing"] == summary["confirmed_missing"] == 0 and not summary["rereading"]


@pytest.mark.parametrize("missing", [True, False])
def test_repairs_of_the_previous_version_are_taken_over(store, monkeypatch, missing):
    """2.48.0 had used the last attempt of this night and noted the part to read again. Nothing would find it twice."""
    sky = [(n, NIGHT + .22, 100.) for n in range(300)]
    if not missing:
        _save(store, [(n, NIGHT + .19, ra) for n, _, ra in sky])
    Service(monkeypatch, sky)
    record = dict(listed=300, stored=300 * (not missing), missing=300 * missing, older=300 * (not missing), unreadable=0,
                  rereads=2 if missing else 1, look=None)
    old = dict(nights={str(NIGHT): record}, again=NIGHT, gaps=[[NIGHT + .2, NIGHT + .24], [NIGHT + .5, NIGHT + .6]], due=0)
    unread = dict(mjd_lo=NIGHT - 3, mjd_hi=NIGHT - 2)
    store.set_state(check.STATE, old)
    store.set_state(check.RECENT_KEY, dict(through_mjd=NIGHT + 1.2, cursor=None, gaps=[unread], turn=3))
    write = store._exec_write

    def dies(_change):
        raise RuntimeError("The process ends here")

    monkeypatch.setattr(store, "_exec_write", dies)
    with pytest.raises(RuntimeError):
        check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT))
    monkeypatch.setattr(store, "_exec_write", write)
    assert store.get_state(check.STATE) == old
    parts = [dict(mjd_lo=lo, mjd_hi=hi, night=NIGHT) for lo, hi in old["gaps"]]
    for _ in range(2):  # A restart takes nothing over twice.
        assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None
        state, recent = store.get_state(check.STATE), store.get_state(check.RECENT_KEY)
        assert recent == dict(through_mjd=NIGHT + 1.2, cursor=None, gaps=[*parts, unread], turn=3)
        assert "gaps" not in state and "again" not in state and "again" in state["nights"][str(NIGHT)]
    # Back to 2.48.0, which leaves the scan's list alone, notes a part of its own, and is replaced again.
    del state["nights"][str(NIGHT)]["again"]
    state["nights"][str(NIGHT - 1)] = dict(record, rereads=1)
    store.set_state(check.STATE, dict(state, again=NIGHT - 1, gaps=[[NIGHT - .9, NIGHT - .8]]))
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None
    recent = store.get_state(check.RECENT_KEY)
    assert recent["gaps"] == [dict(mjd_lo=NIGHT - .9, mjd_hi=NIGHT - .8, night=NIGHT - 1), *parts, unread]
    # The scan reads them, and both nights are compared again.
    _save(store, sky)
    store.set_state(check.RECENT_KEY, dict(recent, gaps=[unread]))
    records = [_night(store), _night(store)]
    assert _numbers(records[0]) == (300, 300, 0, 0) and records[0]["rereads"] == (2 if missing else 1)
    assert records[1]["listed"] == 0 and not check.stream_summary(store)["rereading"]


def test_a_night_that_the_previous_version_began_too_early_waits(store, monkeypatch):
    """After a rollback 2.48.0 does not see the scan's list and compares a night that is not read yet."""
    monkeypatch.setattr(check, "SECONDS", 0)
    sky = [(n, NIGHT + .02 + n / 1000, 10.) for n in range(300)]
    service = Service(monkeypatch, sky)
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None and store.get_state(check.STATE)["job"]
    recent = store.get_state(check.RECENT_KEY)
    # An open interval alone does not send it back: one starts every hour, 15 minutes below the last alert.
    asked = len(service.asked)
    window = dict(floor_mjd=NIGHT + .99, target_mjd=NIGHT + 1.2, cursor=dict(mjd_hi=NIGHT + 1.2))
    store.set_state(check.RECENT_KEY, dict(recent, **window))
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None and len(service.asked) > asked
    store.set_state(check.RECENT_KEY, dict(recent, gaps=[dict(mjd_lo=NIGHT, mjd_hi=NIGHT + .9)]))
    asked = len(service.asked)
    for _ in range(3):
        assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None and len(service.asked) == asked
    _save(store, sky)
    store.set_state(check.RECENT_KEY, recent)
    record = _night(store)
    assert _numbers(record) == (300, 300, 0, 0) and record["rereads"] == 0


def test_losses_that_the_previous_version_still_reads_again_are_not_confirmed(store):
    record = dict(listed=600, stored=0, missing=600, older=0, unreadable=0, rereads=1)
    state = dict(nights={str(NIGHT): record}, again=NIGHT, gaps=[[NIGHT, NIGHT + .1]])
    store.set_state(check.STATE, state)
    summary = check.stream_summary(store)
    assert (summary["missing"], summary["confirmed_missing"], summary["rereading"]) == (600, 0, True)
    store.set_state(check.STATE, dict(nights=state["nights"], job=dict(night=NIGHT, todo=[], record=record)))
    assert check.stream_summary(store)["confirmed_missing"] == 0
    store.set_state(check.STATE, dict(nights=state["nights"]))
    summary = check.stream_summary(store)
    assert summary["confirmed_missing"] == 600 and not summary["rereading"]


@pytest.mark.parametrize("attempts, later", [(5, 9000), (0, 300)])
def test_a_night_waits_for_objects_that_were_in_the_queue_before(store, monkeypatch, attempts, later):
    """They failed often, or the scan has just put them there. They are asked for before the night is compared again."""
    Service(monkeypatch, [(1, NIGHT + .2, 10.)])
    history, now = dict(mjd_hi=NIGHT), int(time.time())
    store._exec_write(lambda c: c.execute("INSERT INTO lsst_locus_retry VALUES('ANT1', ?, ?)", (now + later, attempts)))
    assert _night(store, history)["missing"] == 1
    due, tried = store._exec_read(lambda c: c.execute("SELECT due, attempts FROM lsst_locus_retry").fetchone())
    assert due <= time.time() and tried >= attempts
    state = store.get_state(check.STATE)
    state["nights"][str(NIGHT)]["again"] = state["due"] = 0
    store.set_state(check.STATE, state)
    assert check.check_stream(store, Event(), history=history) is None
    store._exec_write(lambda c: c.execute("UPDATE lsst_locus_retry SET attempts=attempts+1, due=due+600"))
    assert check.check_stream(store, Event(), history=history)["rereads"] == 2


@pytest.mark.parametrize("started", [False, True])
def test_legacy_final_comparison_waits_for_deferred_retry(store, monkeypatch, started):
    """2.48.0 left previously queued IDs in backoff and did not save their link to a night."""
    now = int(time.time())
    clock = [now]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    sky = [(1, NIGHT + .02, 10.), (2, NIGHT + .7, 20.)]
    Service(monkeypatch, sky)
    _save(store, sky[1:])
    history = dict(mjd_hi=NIGHT - 1)
    due = now + 86400
    store._exec_write(lambda c: c.execute("INSERT INTO lsst_locus_retry VALUES('ANT1', ?, 9)", (due,)))
    record = dict(listed=2, stored=1, missing=1, older=0, unreadable=0, rereads=check.MAX_REREADS)
    state = dict(nights={str(NIGHT): record}, due=now)
    if started:
        # The old worker popped 'again' before comparing the first part and saving seen IDs.
        state["job"] = dict(night=NIGHT, todo=[[NIGHT + .5, NIGHT + 1., None]], gaps=[], again=[],
                            record=dict(record, listed=1, stored=0))
        check._keep(store, state, {_oid(1)})
    else:
        store.set_state(check.STATE, dict(state, again=NIGHT))

    other = check.check_stream(store, Event(), history=history)
    assert other and other["listed"] == 0 and str(NIGHT - 1) in store.get_state(check.STATE)["nights"]
    assert not check._seen(store)
    for when in (now + check.PAUSE, due):
        clock[0] = when
        assert check.check_stream(store, Event(), history=history) is None
        assert check.stream_summary(store)["confirmed_missing"] == 0
    assert tuple(store._exec_read(lambda c: c.execute("SELECT due, attempts FROM lsst_locus_retry").fetchone())) == (due, 9)

    _save(store, sky[:1])
    store._exec_write(lambda c: c.execute("DELETE FROM lsst_locus_retry WHERE locus_id='ANT1'"))
    result = check.check_stream(store, Event(), history=history)
    assert _numbers(result) == (2, 2, 0, 0) and result["rereads"] == check.MAX_REREADS
    assert not check.stream_summary(store)["rereading"]


def test_objects_that_the_previous_version_had_sent_to_the_queue_keep_their_time(store, monkeypatch):
    service = Service(monkeypatch, [])
    due = int(time.time()) + 5000
    record = dict(listed=5, stored=4, missing=1, older=0, unreadable=0, rereads=1, look=1)  # Its second look is due too.
    store.set_state(check.STATE, dict(nights={str(NIGHT): record}, again=NIGHT, due=due))
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None and not service.asked
    state = store.get_state(check.STATE)
    queued = state["nights"][str(NIGHT)]["queued"]
    assert state == dict(nights={str(NIGHT): dict(record, again=due, queued=queued)}, due=due) and abs(queued - time.time()) < 60
    store.set_state(check.STATE, dict(state, due=0))
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT)) is None and not service.asked
    assert _night(store)["rereads"] == 1


def test_only_nights_that_both_scans_passed_are_checked(store, monkeypatch):
    service = Service(monkeypatch, [])
    # The history scan is in the middle of the night before.
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT - .5))["listed"] == 0
    assert all(f'"gte": {NIGHT}' in params["elasticsearch_query"] for params in service.asked) and len(service.asked) == 12
    state = store.get_state(check.STATE)
    assert state["due"] > time.time()
    state["due"] = 0
    store.set_state(check.STATE, state)
    assert check.check_stream(store, Event(), history=dict(mjd_hi=NIGHT - .5)) is None
    # An unread part holds up the nights that it touches, and no others.
    recent, done = store.get_state(check.RECENT_KEY), dict(done=True)
    everything = dict(floor_mjd=check.FIRST_NIGHT, target_mjd=NIGHT + 1.3, cursor=dict(mjd_hi=2))
    store.set_state(check.RECENT_KEY, dict(recent, **everything))
    assert check.check_stream(store, Event(), history=done) is None
    store.set_state(check.RECENT_KEY, dict(recent, gaps=[dict(mjd_lo=NIGHT - 1.5, mjd_hi=NIGHT - .5)], **dict(
        everything, floor_mjd=NIGHT + 1.19)))
    assert check.check_stream(store, Event(), history=done)["listed"] == 0
    assert list(store.get_state(check.STATE)["nights"]) == [str(NIGHT), str(NIGHT - 3)]


def test_the_check_begins_before_the_first_rubin_object():
    """The oldest one in ANTARES has its last alert on MJD 60973.1."""
    assert sync.MIN_MJD < check.FIRST_NIGHT <= 60973


def test_alerts_that_arrive_late_are_found_by_a_second_look(store, monkeypatch):
    end, now = (NIGHT + 1 - 40587) * 86400, [0]
    monkeypatch.setattr(check, "time", SimpleNamespace(time=lambda: now[0], monotonic=time.monotonic))
    store.set_state(check.RECENT_KEY, dict(through_mjd=NIGHT + 1.2, cursor=None))
    sky = [(n, NIGHT + .2, 10.) for n in range(20)]
    _save(store, sky[:15])
    service = Service(monkeypatch, sky[:15])
    history = dict(mjd_hi=NIGHT)
    now[0] = end + 43200
    assert _numbers(check.check_stream(store, Event(), history=history)) == (15, 15, 0, 0)
    service.sky = sky  # Five objects arrive a day later. The scan has passed the night.
    now[0] = end + 2 * 86400
    assert check.check_stream(store, Event(), history=history) is None
    now[0] = end + 3 * 86400
    assert _numbers(check.check_stream(store, Event(), history=history)) == (20, 15, 5, 0)
    assert _queue(store) == {f"ANT{n}" for n in range(15, 20)}
    # The queue is slow, and then it gets no answer. The number is not frozen after the last reread.
    now[0] += 7 * 3600
    assert check.check_stream(store, Event(), history=history) is None
    for _ in range(check.MAX_REREADS):
        store._exec_write(lambda c: c.execute("UPDATE lsst_locus_retry SET due=?", (int(now[0]),)))
        assert check.check_stream(store, Event(), history=history)["missing"] == 5
        now[0] += 7 * 3600
    now[0] += 86400
    assert check.check_stream(store, Event(), history=history) is None
    _save(store, sky)
    now[0] += 4 * 86400
    assert _numbers(check.check_stream(store, Event(), history=history)) == (20, 20, 0, 0)
    now[0] += 90 * 86400
    assert check.check_stream(store, Event(), history=history) is None  # Complete. Not read again.
    assert "look" not in json.dumps(check.stream_summary(store))


@pytest.mark.parametrize("seconds", [45., 0])
def test_a_search_that_always_fails_does_not_hold_up_the_night(store, monkeypatch, seconds):
    monkeypatch.setattr(check, "SECONDS", seconds)
    sky = [(n, NIGHT + n / 300, 10.) for n in range(300)]
    _save(store, [row for row in sky if row[0] != 200])
    service = Service(monkeypatch, sky)
    broken, answer = NIGHT + 100 / 300, service.answer

    def fails_there(request):
        if request.method == "GET":
            must = json.loads(request.url.params["elasticsearch_query"])["query"]["bool"]["must"]
            ranges = {key: limits for clause in must for key, limits in clause.get("range", {}).items()}
            when, ra = ranges["properties.newest_alert_observation_time"], ranges.get("ra", {})
            if when["gte"] <= broken < when["lt"] and ra.get("gte", 0) <= 10. < ra.get("lt", 361):
                return httpx.Response(500)
        return answer(request)
    service.answer = fails_there
    record = _night(store)
    assert _numbers(record) == (299, 298, 1, 0) and record["unreadable"] == 1  # The other lost object is found.
    summary = check.stream_summary(store)
    assert summary["unreadable"] == 1 and summary["failing"] == 0 and summary["rereading"]


def test_newer_alerts_of_another_survey_are_no_loss(store, monkeypatch):
    sky = [(n, NIGHT + .5, 10.) for n in range(3)]
    rows = {n: _row(f"ANT{n}", [_oid(n)], NIGHT + .5) for n in range(3)}
    for n, newest in enumerate(("ztf_candidate:3503", "lsst:17", "ztf_candidate:3504")):
        rows[n]["properties"]["newest_alert_id"] = newest
    Service(monkeypatch, sky, rows=rows)
    _save(store, [(0, NIGHT - 2, 10.), (1, NIGHT - 2, 10.)])
    assert _numbers(_night(store)) == (3, 2, 1, 1) and _queue(store) == {"ANT1", "ANT2"}


def test_a_night_that_only_fink_lists_is_shown(store, monkeypatch):
    service = Service(monkeypatch, [])
    answer = service.answer
    service.answer = lambda request: (httpx.Response(200, json=[{"f:objects": 290000, "f:alerts": 400000}])
                                      if request.method == "POST" else answer(request))
    assert _numbers(_night(store)) == (0, 0, 0, 0)
    night, = check.stream_summary(store)["nights"]
    assert night["listed"] == 0 and night["fink_objects"] == 290000


def test_an_unsafe_antares_id_is_not_queued(store, monkeypatch):
    Service(monkeypatch, [(1, NIGHT + .5, 10.)], rows={1: _row("ANT1/../../x", [_oid(1)], NIGHT + .5)})
    record = _night(store)
    assert _numbers(record) == (1, 0, 1, 0) and record["unreadable"] == 1 and not _queue(store)


def test_an_answer_that_trickles_in_ends_with_the_time():
    class Drip(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(20):
                time.sleep(.02)
                yield b" "

    def ask(until):
        with check.within(until) as client:
            client._transport = httpx.MockTransport(lambda _r: httpx.Response(200, stream=Drip()))
            return client.get("https://antares.example/loci")
    began = time.monotonic()
    with pytest.raises(httpx.ReadTimeout):
        ask(began + .1)
    assert time.monotonic() - began < 1
    with pytest.raises(httpx.ReadTimeout):
        ask(began)
    assert len(ask(began + 60).content) == 20


@pytest.mark.parametrize("fault", ["timeout", "short page", "error with status 200"])
def test_failure_never_gives_a_result_and_the_check_goes_on_later(store, monkeypatch, fault):
    monkeypatch.setattr(check, "SECONDS", 0)  # Three pieces per cycle.
    sky = [(n, NIGHT + n / 300, 10.) for n in range(300)]
    _save(store, sky)
    service = Service(monkeypatch, sky)
    history, answer = dict(mjd_hi=NIGHT), service.answer
    assert check.check_stream(store, Event(), history=history) is None
    assert check.stream_summary(store)["checking"] == "2025-11-21"

    def broken(request):
        if fault == "timeout":
            raise httpx.ReadTimeout("down")
        reply = answer(request).json()
        if fault == "short page":
            return httpx.Response(200, json=dict(reply, data=reply["data"][:-1]))
        return httpx.Response(200, json=dict(reply, errors=[{"status": 503}]))
    service.answer = broken
    assert check.check_stream(store, Event(), history=history) is None
    state = store.get_state(check.STATE)
    assert len(state["job"]["todo"]) == 9 and state["job"]["record"]["listed"] == 75 and state["due"] > time.time()
    assert check.stream_summary(store)["nights"] == []
    service.answer = answer
    assert check.check_stream(store, Event(), history=history) is None  # Waits.
    assert _numbers(_night(store)) == (300, 300, 0, 0)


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
    asked.clear()
    with httpx.Client(transport=httpx.MockTransport(lambda _r: asked.append(1) or httpx.Response(503))) as client:
        assert sparse.fetch_sparse_histories(loci, client) == {}
        # The next pages do not wait for Fink again.
        assert sparse.fetch_sparse_histories(loci, client) == {} and len(asked) == 1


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


def test_a_known_object_with_a_newer_ztf_alert_is_not_counted_as_new(store, monkeypatch):
    # Otherwise the scan would read an interval with such objects again and again.
    locus = _locus(301)
    locus["properties"].update(newest_alert_id="ztf_candidate:3503", newest_alert_observation_time=61003., num_alerts=3)
    alerts = [sparse._alert(row) for row in _points(301)]
    monkeypatch.setattr(ant, "fetch_antares_lsst_loci", lambda *_a, **_k: [locus])
    monkeypatch.setattr(ant, "fetch_antares_locus_alerts_and_cats", lambda *_a, **_k: (alerts, []))
    monkeypatch.setattr(sparse, "fetch_sparse_histories", lambda *_a: {})  # Fink has nothing, so ANTARES is asked.
    monkeypatch.setattr(store, "upsert_alert", lambda **_k: None)
    scorer, known = SimpleNamespace(is_v2=True, score_one=lambda _tok: {}), {}
    monkeypatch.setattr(store, "get_known_antares_loci", lambda: known)
    scored = []
    for saved in (None, 61000.1, 61000.2):
        if saved:
            known["ANT301"] = saved
        page = ant.poll_live_antares_lsst(store, scorer, tags=("rubin_all",), per_tag=60, max_total=60, audit_backfill=True)
        scored.append((page["scored"], page["errors"]))
    assert scored == [(1, 0), (1, 0), (0, 0)]
