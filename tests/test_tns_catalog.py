"""End-to-end offline staging, cache integrity and prospective evidence tests."""
from contextlib import closing
import csv
from datetime import datetime, timedelta, timezone
import io
import sqlite3
import threading
import zipfile

import httpx
import pytest

from broker import tns_catalog as tns
from broker.lsst_db import _compress_json
from broker.tns_staging import filename, _FIELDS

MIDNIGHT = datetime(2026, 12, 25, tzinfo=timezone.utc)
OID = "170028513377124457"
EV = dict(dia_object_id=OID, ra_deg=24.0, dec_deg=12.0, updated_at="old")
HOUR = timedelta(hours=1)


def entry(objid=1, *, ra=24, received="2026-12-24 23:55:00", modified="2026-12-25 00:00:01"):
    data = dict(objid=objid, name_prefix="AT", name=f"2026ex{objid}", ra=ra, declination=12,
                time_received=received, lastmodified=modified, source_group="Rubin")
    return [data.get(k, "") for k in _FIELDS]


def archive(end, *entries, day=MIDNIGHT):
    out = io.StringIO(newline="")
    stamp = f"{day:%Y-%m-%d 00:00:00}" if end is None else f"{end-HOUR:%Y-%m-%d %H:00:00} - {end:%H:00:00}"
    out.write(stamp + "\n")
    if entries:
        csv.writer(out, lineterminator="\n").writerows([_FIELDS, *entries])
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr(filename(end).removesuffix(".zip"), out.getvalue())
    return data.getvalue()


def blob(oid=OID):
    return _compress_json(dict(mjd=[61395.0, 61396.0], flux_fluxcal=[1, -3], flux_err_fluxcal=[1, 1],
                               detected=[False, True], point_dia_object_id=[oid, oid]))


@pytest.fixture
def cache(tmp_path, monkeypatch):
    path = tmp_path / "rubin.db"
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("""CREATE TABLE lsst_alerts(dia_object_id TEXT PRIMARY KEY, ra_deg REAL, dec_deg REAL,
                    updated_at TEXT, lc_blob BLOB)""")
        con.execute("INSERT INTO lsst_alerts VALUES (?,24,12,'old',?)", (OID, blob()))

    class Clock(datetime):
        moment = MIDNIGHT

        @classmethod
        def now(cls, tz=None):
            return cls.moment

    monkeypatch.setattr(tns, "datetime", Clock)
    monkeypatch.setattr(tns, "_MIN_FULL", 1)
    files = {filename(None): archive(None, entry())}
    calls = []

    def download(name, guest):
        calls.append(name)
        assert guest == "Guest"
        result = files[name]
        if isinstance(result, Exception):
            raise result
        return result

    def run(hour=0, *, minute=8):
        Clock.moment = MIDNIGHT + HOUR * hour + timedelta(minutes=minute)
        tns.sync_once(path, "Guest", threading.Event())
        return tns.catalog_status(path)

    monkeypatch.setattr(tns.tns_staging, "download", download)
    return path, files, calls, run


def test_local_cache_never_writes_primary_or_backdates_replay(cache):
    path, files, calls, run = cache
    before = path.read_bytes()
    assert tns.catalog_status(path)["state"] == "disabled"
    assert tns.local_match(path, EV) is None
    tns.sync_once(path, " ", threading.Event())
    assert not tns._path(path).exists()
    s = run()
    assert s["state"] == "ready" and s["checked"] == s["matched"] == s["earlier"] == 1
    item = s["candidates"][0]
    assert item == tns.local_match(path, EV)
    assert item["first_detection_mjd"] == 61396 and item["source_group"] == "Rubin"
    assert item["dia_object_id"] == OID and not item["broker_before_report"]
    assert tns.local_match(path, dict(EV, updated_at="new")) is None
    assert tns.local_match(path, dict(EV, ra_deg=22)) is None
    assert tns.catalog_status(path, offset=1)["candidates"] == []
    assert run() == s and len(calls) == 1
    assert path.read_bytes() == before


def test_stale_hour_does_not_block_newer_files_or_undo_updates(cache):
    path, files, calls, run = cache
    first, second, third = [MIDNIGHT + i * HOUR for i in (1, 2, 3)]
    files[filename(first)] = archive(first - 24 * HOUR)
    files[filename(second)] = archive(second, entry(ra=33, modified="2026-12-25 01:30:00"))
    s = run(2)
    assert s["state"] == "delayed" and s["missing_hours"] == 1
    assert s["through_utc"] == tns._iso(MIDNIGHT) and s["last_applied_utc"] == tns._iso(second)
    assert s["matched"] == 0
    run(2)
    assert len(calls) == 3
    files[filename(first)] = archive(first, entry(ra=24, modified="2026-12-25 00:45:00"))
    files[filename(third)] = archive(third)
    s = run(3)
    assert s["state"] == "ready" and not s["missing_hours"] and s["matched"] == 0
    assert s["through_utc"] == tns._iso(third)
    with closing(tns._readonly(tns._path(path))) as con:
        assert tns.match_position(con, 33, 12)["objid"] == 1
        assert tns.match_position(con, 24, 12) is None


def test_gap_closes_with_next_midnight_snapshot(cache):
    path, files, calls, run = cache
    first = MIDNIGHT + HOUR
    files[filename(first)] = archive(first - 24 * HOUR)
    assert run(1)["missing_hours"] == 1
    files[filename(None)] = archive(None, entry(), entry(2, ra=13), day=MIDNIGHT + 24 * HOUR)
    s = run(24, minute=21)
    assert s["objects"] == 2 and s["missing_hours"] == 0 and s["state"] == "ready"


def test_stale_first_hour_and_delayed_midnight_rotation_preserve_gap(cache):
    _, files, calls, run = cache
    first = MIDNIGHT + HOUR
    tomorrow = MIDNIGHT + 24 * HOUR
    files[filename(first)] = archive(first - 24 * HOUR, entry(9, modified="2026-12-24 00:10:00"))
    for hour in range(2, 23):
        end = MIDNIGHT + hour * HOUR
        files[filename(end)] = archive(end)
    late = entry(2, ra=33, modified="2026-12-25 22:59:00")
    files[filename(tomorrow - HOUR)] = archive(tomorrow - HOUR, late)

    # Full snapshot plus 23 deltas, at most four calls per pass.
    for _ in range(6):
        count = len(calls)
        s = run(23)
        assert len(calls) - count == 4
    assert s["objects"] == 2 and s["missing_hours"] == 1
    assert s["through_utc"] == tns._iso(MIDNIGHT)
    assert s["last_applied_utc"] == tns._iso(tomorrow - HOUR)

    # Give the midnight export time to rotate. Yesterday's full file is
    # still being served, so it cannot erase later deltas or clear the gap.
    assert run(24, minute=14)["missing_hours"] == 1 and len(calls) == 24
    s = run(24, minute=15)
    assert s["state"] == "delayed" and s["objects"] == 2 and s["missing_hours"] == 1
    assert s["through_utc"] == tns._iso(MIDNIGHT)
    assert s["last_applied_utc"] == tns._iso(tomorrow - HOUR)
    files[filename(None)] = archive(None, entry(), late, entry(3, ra=45), day=tomorrow)
    assert run(24, minute=44)["missing_hours"] == 1 and len(calls) == 25
    s = run(24, minute=45)
    assert calls[24:] == [filename(None), filename(None)]
    assert s["state"] == "ready" and s["objects"] == 3 and s["missing_hours"] == 0
    assert s["through_utc"] == s["last_applied_utc"] == tns._iso(tomorrow)


def test_local_witness_and_ambiguous_position(cache):
    path, files, calls, run = cache
    files[filename(None)] = archive(None, entry(ra=25))
    assert run()["matched"] == 0
    first, second = MIDNIGHT + HOUR, MIDNIGHT + 2 * HOUR
    stamp = "2026-12-25 00:32:00"
    files[filename(first)] = archive(first, entry(2, received=stamp, modified=stamp))
    s = run(1)
    assert s["broker_earlier"] == 1 and s["candidates"][0]["broker_before_report"]
    assert s["candidates"][0]["verified_utc"] == "2026-12-25T00:08:00Z"
    files[filename(second)] = archive(second, entry(3, modified="2026-12-25 01:01:00"))
    s = run(2)
    assert s["ambiguous"] == 1 and s["matched"] == s["earlier"] == s["broker_earlier"] == 0
    item = tns.local_match(path, EV)
    assert item["candidate_count"] == 2 and item["days_before_report"] is None


@pytest.mark.parametrize("bad", [blob("9999"), b"corrupt"])
def test_history_replacement_and_retention(cache, bad):
    path, files, calls, run = cache
    assert run()["earlier"] == 1
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("UPDATE lsst_alerts SET updated_at='new', lc_blob=?", (bad,))
    s = run()
    assert s["matched"] == 1 and not s["earlier"] and tns.local_match(path, EV) is None
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("DELETE FROM lsst_alerts")
    assert run()["checked"] == 0


def test_partial_file_is_rolled_back_and_retried(cache):
    path, files, calls, run = cache
    assert run()["matched"] == 1
    end = MIDNIGHT + HOUR
    files[filename(end)] = archive(end, entry(ra=40), entry(2, ra=500))
    s = run(1)
    assert s["state"] == "delayed" and s["through_utc"] == tns._iso(MIDNIGHT)
    with closing(tns._readonly(tns._path(path))) as con:
        assert tns.match_position(con, 24, 12)["objid"] == 1
    files[filename(end)] = archive(end, entry(ra=40))
    assert run(1, minute=20)["matched"] == 1 and len(calls) == 2
    assert run(1, minute=40)["matched"] == 0 and len(calls) == 3


def test_bootstrap_honors_retry_after_and_rejects_shrinking_snapshot(cache):
    path, files, calls, run = cache
    files[filename(None)] = httpx.HTTPStatusError("unavailable", request=httpx.Request("GET", "https://example.org"),
                                                response=httpx.Response(429, headers={"Retry-After": "1800"}))
    assert run()["state"] == "unavailable"
    files[filename(None)] = archive(None, entry(), entry(2, ra=33))
    assert run(minute=30)["state"] == "unavailable" and len(calls) == 1
    assert run(minute=40)["objects"] == 2
    files[filename(None)] = archive(None, entry(), day=MIDNIGHT + 24 * HOUR)
    s = run(24)
    assert s["objects"] == 2 and s["state"] == "delayed"
    assert s["through_utc"] == tns._iso(MIDNIGHT)


@pytest.mark.parametrize("ids", [None, [OID, None], []])
def test_legacy_or_incomplete_ids_only_supply_positions(cache, ids):
    path, files, calls, run = cache
    from broker.lsst_db import _decompress_json
    lc = _decompress_json(blob())
    if ids is None:
        del lc["point_dia_object_id"]
    else:
        lc["point_dia_object_id"] = ids
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("UPDATE lsst_alerts SET lc_blob=?", (_compress_json(lc),))
    s = run()
    assert s["matched"] == s["unverified"] == 1 and s["earlier"] == 0
    match = tns.local_match(path, EV)
    assert not match["detection_verified"] and match["first_detection_utc"] is None


def test_future_receipt_cannot_create_a_prospective_claim(cache):
    path, files, calls, run = cache
    files[filename(None)] = archive(None, entry(received="2026-12-26 00:32:00"))
    s = run()
    assert s["broker_earlier"] == s["earlier"] == 0
    assert tns.local_match(path, EV)["days_before_report"] is None
