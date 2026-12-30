"""Prepared Rubin plots must match the ordinary, revision-checked replay exactly."""
import asyncio
from contextlib import closing, contextmanager
import zlib
import json
import sqlite3
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from broker import lsst_api, replay_cache, replay_queue

OID = "170000000000000008"
URL = "/api/v1/lsst/alerts/" + OID + "/prob-curve"
FIRST = {"progressive": True, "defer_timeline": True}


def photometry(n):
    return dict(mjd=list(range(60000, 60000 + n)), band=["g"] * n,
                flux_fluxcal=[5.0] * n, flux_err_fluxcal=[1.0] * n)


@contextmanager
def server(tmp_path, monkeypatch, phot, calls, model="v1"):
    def score(tokens):
        calls.extend([1] * len(tokens))
        return [dict(top_class="SNIa", top_prob=.65, probabilities={"SNIa": .65, "AGN": .35})
                for _ in tokens]

    monkeypatch.setenv("BINML_REPLAY_CACHE_DIR", str(tmp_path / "charts"))
    monkeypatch.setattr(replay_cache, "scorer_key", lambda *args: model)
    monkeypatch.setattr(lsst_api, "OnnxLSSTEnsembleScorer", lambda *a, **kw:
                        SimpleNamespace(is_v2=True, meta_dim=15, score_batch=score))
    monkeypatch.setattr(lsst_api, "tokenize_lsst_v2_lightcurve",
                        lambda **kw: {"meta": kw["meta_vec"], "n_valid": min(384, len(kw["mjd"]))})
    sem = asyncio.Semaphore(2)
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path / "light.db", bundle_dir=tmp_path, require_admin=lambda _: None,
        compute_sem_getter=lambda: sem)
    monkeypatch.setattr(store, "get_alert", lambda oid: {"fink_main_label": "ANTARES:test"})
    monkeypatch.setattr(store, "get_lightcurve", lambda oid: phot)
    monkeypatch.setattr(store, "list_alerts", lambda **kw:
                        [{"dia_object_id": OID, "n_dia_sources": len(phot["mjd"])}])
    app = FastAPI()
    app.include_router(router)
    with closing(store), TestClient(app) as client:
        yield client


def fill(client):
    data = client.get(URL, params=FIRST).raise_for_status().json()
    pts = data["points"]
    while data["next_page"] is not None:
        data = client.get(URL, params=dict(page=data["next_page"], revision=data["revision"],
                                           progressive=True)).raise_for_status().json()
        pts.extend(data["points"])
    return sorted(pts, key=lambda p: p["epoch"]), data


def test_all_1902_epochs_in_one_response_after_restart(tmp_path, monkeypatch):
    phot = photometry(1902)
    calls = []
    with server(tmp_path, monkeypatch, phot, calls) as client:
        points, last = fill(client)
        assert last["page"] == 40 and len(calls) == len(points) == 1902
    calls.clear()
    with server(tmp_path, monkeypatch, phot, calls) as client:
        data = client.get(URL, params=FIRST).raise_for_status().json()
        assert data["through_page"] == 40 and data["next_page"] is None
        assert data["points"] == points and not calls
        assert data["replay_scope"] != last["replay_scope"]
        assert data["tns_report"] is None and data["timeline_deferred"]
        assert client.get(URL, params=dict(FIRST, revision="wrong")).status_code == 409
        assert len(client.get(URL, params={"max_points": 7}).json()["points"]) == 7
        assert len(calls) == 7
        phot["flux_fluxcal"][33] += 1
        assert client.get(URL, params=FIRST).json()["next_page"] == 1
        assert len(calls) == 31


def test_automatic_preparation_through_router_lifespan(tmp_path, monkeypatch):
    calls, done = [], []

    async def one_sweep(archive, store, fetch, join):
        assert replay_cache.warming.get()
        source = fake_store([OID])
        await archive.scan(source)
        while (job := archive.next_job(2, False)):
            page = await fetch(OID, job["page"], job["revision"])
            archive.record(source, job, page, join)
        done.append(replay_queue.status(tmp_path / "charts")["ready_epochs"])

    monkeypatch.setenv("BINML_REPLAY_PREWARM", "1")
    monkeypatch.setattr(replay_queue, "backfill", one_sweep)
    phot = photometry(145)
    with server(tmp_path, monkeypatch, phot, calls) as client:
        async def wait():
            for _ in range(100):
                if done:
                    return
                await asyncio.sleep(.01)
        client.portal.call(wait)
        assert done == [145] and len(calls) == 145
        assert len(client.get(URL, params=FIRST).json()["points"]) == 145
        assert len(calls) == 145
    monkeypatch.delenv("BINML_REPLAY_PREWARM")
    with server(tmp_path, monkeypatch, phot, calls, model="v2") as client:
        assert client.get(URL, params=FIRST).json()["next_page"] == 1
        assert len(calls) == 145 + 28


def test_archive_rejects_incomplete_curves_and_bad_entries(tmp_path, monkeypatch):
    cache = replay_cache.ReplayArchive(tmp_path, "m")
    times = list(range(150))
    data = dict(dia_object_id=OID, points=[dict(epoch=t, mjd=t, probs={}) for t in times],
                total_epochs=len(times), revision="r", page=0, through_page=3, next_page=None,
                timeline_deferred=True, tns_report=None, replay_scope="retired")
    for changes in (dict(next_page=4), dict(tns_report={"name": "X"}), dict(points=data["points"][:-1]),
                    dict(dia_object_id="../path"), dict(points=data["points"][::-1])):
        assert not cache.save(dict(data, **changes), times)
    other = tmp_path / (OID + ".json.gz")
    other.write_bytes(b"unrelated")
    assert cache.save(data, times)
    blob = cache.db.execute("SELECT data FROM plots WHERE oid=?", (OID,)).fetchone()[0]
    assert "replay_scope" not in json.loads(zlib.decompress(blob))
    assert cache.load(OID, "x", times, "new") is None
    assert cache.load(OID, "r", times[::-1], "new") is None
    assert cache.load("../path", "r", times, "new") is None
    # Complete records now persist across the former 128-plot eviction boundary.
    for n in range(150):
        assert cache.save(dict(data, dia_object_id=str(n + 1)), times)
    assert cache.load(OID, "r", times, "new")
    with cache.db:
        cache.db.execute("UPDATE plots SET data=? WHERE oid=?", (b"truncated", OID))
    assert cache.load(OID, "r", times, "new") is None
    assert cache.load("1", "r", times, "new")
    assert other.read_bytes() == b"unrelated"
    cache.close()


def fake_store(ids):
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE lsst_alerts(dia_object_id TEXT PRIMARY KEY, lc_blob BLOB,
        ra_deg REAL, dec_deg REAL, hostgal_photoz REAL, hostgal_photoz_err REAL,
        n_valid_obs INTEGER, n_dia_sources INTEGER, fink_main_label TEXT)""")
    db.executemany("INSERT INTO lsst_alerts VALUES (?,X'0102',0,1,NULL,NULL,200,200,NULL)",
                   [(oid,) for oid in ids])
    db.commit()
    return SimpleNamespace(db=db, _exec_read=lambda fn: fn(db))


def test_invalid_cursor_stops_preparation(tmp_path):
    source = fake_store([OID])
    with closing(replay_cache.ReplayArchive(tmp_path, "m")) as archive:
        asyncio.run(archive.scan(source))
        job = archive.next_job(2, False)
        page = dict(dia_object_id=OID, points=[{}], page=0, revision="r", next_page=0)
        with pytest.raises(ValueError, match="Non-advancing"):
            archive.record(source, job, page, None)


def test_scheduler_rotates_past_slow_or_failing_objects(tmp_path, monkeypatch):
    source = fake_store(["1", "2", "3"])
    source.db.execute("UPDATE lsst_alerts SET n_valid_obs=2,n_dia_sources=2 WHERE dia_object_id='3'")
    calls = []

    async def fetch(oid, page, revision):
        calls.append(oid)
        if oid == "1":
            raise ValueError("damaged input")
        if oid == "2":
            raise asyncio.CancelledError
        return dict(dia_object_id=oid, points=[])

    monkeypatch.setattr(replay_queue, "_RESERVE", 0)
    with closing(replay_cache.ReplayArchive(tmp_path, "m")) as archive:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(replay_queue.backfill(archive, source, fetch, None))
        assert calls == ["3", "1", "2"]
        assert replay_queue.status(tmp_path)["states"] == {"empty": 1, "retry": 1, "pending": 1}
        assert archive.next_job(2, False)["oid"] == "2"


def test_full_scan_repair_fairness_and_restart(tmp_path):
    source = fake_store([str(i) for i in range(1060)])
    with closing(replay_cache.ReplayArchive(tmp_path, "m")) as archive:
        asyncio.run(archive.scan(source))
        assert replay_queue.status(tmp_path)["total"] == 1060
        job = archive.next_job(2, False)
        assert job["oid"] == "0"
        old = replay_queue.snapshot(source, "0")
        source.db.execute("UPDATE lsst_alerts SET lc_blob=X'0201' WHERE dia_object_id='0'")
        source.db.execute("DELETE FROM lsst_alerts WHERE dia_object_id='899'")
        source.db.execute("INSERT INTO lsst_alerts VALUES ('new',X'11',0,1,NULL,NULL,2,9000,NULL)")
        asyncio.run(archive.scan(source))
        new = archive.next_job(2, False)
        assert new["oid"] == "0" and new["source"] != job["source"] and new["queued"] == job["queued"]
        assert not archive.publish(source, old, {"dia_object_id":"0"}, [])
        archive.promote("new")
        assert archive.next_job(2, True)["oid"] == "new"
        assert replay_queue.status(tmp_path)["total"] == 1060
        assert not archive.db.execute("SELECT * FROM jobs WHERE oid='899'").fetchone()
        page = dict(dia_object_id="0", points=[dict(epoch=0, mjd=1, probs={"AGN":.9}, top_class="AGN",
                    top_prob=.9, is_flat=False, utc="a")], page=0, revision="r", next_page=1,
                    total_epochs=2, timeline_deferred=True, tns_report=None,
                    milestones=dict(first_obs_mjd=1, latest_obs_mjd=2))
        archive.record(source, new, page, lsst_api._join_replay_pages)
        assert replay_queue.status(tmp_path)["partial"] == 1
    with closing(replay_cache.ReplayArchive(tmp_path, "m")) as archive:
        asyncio.run(archive.scan(source))
        resumed = archive.next_job(2, False)
        assert resumed["oid"] == "0" and resumed["page"] == 1 and resumed["revision"] == "r"
        last = dict(page, page=1, next_page=None, points=[dict(page["points"][0], epoch=1, mjd=2)])
        archive.record(source, resumed, last, lsst_api._join_replay_pages)
        assert archive.load("0", "r", [1, 2], "new")
        assert not archive.publish(source, old, dict(page,revision="stale"), [1])
        assert archive.load("0", "r", [1, 2], "new")
        assert replay_queue.status(tmp_path)["ready_epochs"] == 2
        archive.db.execute("DELETE FROM plots WHERE oid='0'")
        archive.db.commit()
        asyncio.run(archive.scan(source))
        assert replay_queue.status(tmp_path)["states"] == {"pending": 1060}
    with closing(replay_cache.ReplayArchive(tmp_path, "different model")) as archive:
        asyncio.run(archive.scan(source))
        assert archive.next_job(2, False)["source"] != resumed["source"]


def test_backfill_rests_long_enough_to_keep_burst_credit(monkeypatch):
    monkeypatch.delenv("BINML_REPLAY_CPU_SHARE", raising=False)
    share = replay_queue.cpu_share()
    assert share <= .1
    monkeypatch.setattr(replay_queue, "clocks", lambda: (102., 53.))
    assert replay_queue.rest((100., 50.), share) == pytest.approx(3 * (1 / share - 1))  # two threads: 3 CPU s in 2 s
    assert replay_queue.rest((0., 53.), share) == replay_queue._MAX_REST
    assert replay_queue.rest((100., 50.), 1.) == 0
    for text, expected in (("0.5", .5), ("9", 1.), ("0", .01), ("no", share), ("nan", share)):
        monkeypatch.setenv("BINML_REPLAY_CPU_SHARE", text)
        assert replay_queue.cpu_share() == expected


def test_backfill_loop_rests_after_every_slice(monkeypatch):
    naps, jobs = [], [dict(oid="1", page=0, revision=None, source=b"", attempts=0)] * 3
    ticks = iter(range(10**6))

    async def nap(seconds):
        naps.append(seconds)
        if len(naps) == 3:
            raise asyncio.CancelledError

    async def scan(_store):
        pass

    async def fetch(*_a):
        return {}
    archive = SimpleNamespace(directory=".", scan=scan, next_job=lambda *_a: jobs.pop() if jobs else None,
                              record=lambda *_a: None, retry=lambda *_a: None)
    monkeypatch.delenv("BINML_REPLAY_CPU_SHARE", raising=False)
    monkeypatch.setattr(replay_queue, "_RESERVE", 0)
    monkeypatch.setattr(replay_queue, "clocks", lambda: (next(ticks), 0))  # each slice takes one second
    monkeypatch.setattr(replay_queue.asyncio, "sleep", nap)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(replay_queue.backfill(archive, None, fetch, None))
    assert naps == pytest.approx([1 / replay_queue.cpu_share() - 1] * 3)


def test_dashboard_priority_and_browser_finish_supersedes_worker(tmp_path):
    source = fake_store(["old", "big", "click"])
    source.db.execute("UPDATE lsst_alerts SET n_dia_sources=1828 WHERE dia_object_id='big'")
    with closing(replay_cache.ReplayArchive(tmp_path, "model")) as archive:
        asyncio.run(archive.scan(source))
        assert archive.next_job(2, False)["oid"] == "old"
        active = archive.next_job(2, True)
        assert active["oid"] == "big"
        archive.promote("click")
        assert archive.next_job(2, True)["oid"] == "click"
        row = replay_queue.snapshot(source, "big")
        data = dict(dia_object_id="big", revision="r", points=[dict(epoch=0, mjd=1, probs={})],
                    page=0, next_page=None, total_epochs=1, timeline_deferred=True, tns_report=None)
        assert archive.publish(source, row, data, [1])
        archive.retry(active)
        archive.record(source, active, dict(data, next_page=1), None)
        assert archive.load("big", "r", [1], "scope")
        assert replay_queue.status(tmp_path)["states"] == {"pending": 2, "ready": 1}
        assert not archive.db.execute("SELECT * FROM parts").fetchall()
        assert archive.next_job(2, False)["oid"] == "old"


def test_arrivals_include_updates_and_do_not_advance_past_a_failed_batch(tmp_path, monkeypatch):
    source = fake_store([OID, "old"])
    source.db.execute("ALTER TABLE lsst_alerts ADD COLUMN latest_mjd REAL")
    source.db.execute("CREATE INDEX idx_lsst_latest_mjd ON lsst_alerts(latest_mjd DESC)")
    with closing(replay_cache.ReplayArchive(tmp_path, "m")) as archive:
        assert not archive.discover_arrivals(source)
        asyncio.run(archive.scan(source))
        original = archive.next_job(2, False)
        before = archive.db.execute("SELECT * FROM scans").fetchone()
        source.db.execute("DELETE FROM lsst_alerts WHERE dia_object_id='old'")
        source.db.execute("UPDATE lsst_alerts SET latest_mjd=62000,lc_blob=X'03'")
        source.db.executemany("INSERT INTO lsst_alerts(rowid,dia_object_id,lc_blob,n_valid_obs,"
                              "n_dia_sources,latest_mjd) VALUES(?,?,X'00',1,1,61000)",
                              [(i+3, str(i)) for i in range(513)])
        with monkeypatch.context() as m:
            def blocked(*args):
                raise sqlite3.OperationalError("database is locked")
            m.setattr(archive, "_discover", blocked)
            with pytest.raises(sqlite3.OperationalError):
                archive.discover_arrivals(source)
        assert archive.discover_arrivals(source)
        assert archive.next_job(2, True)["source"] != original["source"]
        assert archive.next_job(0, True)["urgent"]
        assert not archive.discover_arrivals(source)
        assert replay_queue.status(tmp_path)["total"] == 515
        assert archive.db.execute("SELECT * FROM scans").fetchone() == before
        asyncio.run(archive.scan(source))
        assert replay_queue.status(tmp_path)["total"] == 514
        # A repair older than the most recent 512 is still noticed on a stale cursor.
        job = archive.next_job(2, True)
        source.db.execute("UPDATE lsst_alerts SET latest_mjd=60000,lc_blob=X'07' WHERE dia_object_id=?", (OID,))
        archive.retry(job, source)
        current = archive.next_job(2, True)
        assert current["source"] != job["source"] and current["attempts"] == 0


def test_lane_budget_shares_service_time_and_lends_idle_capacity():
    budget = replay_queue._LaneBudget()
    costs = [0., 0., 0.]
    active = {0, 1, 2}
    archive = SimpleNamespace(next_job=lambda lane, priority: (lane, priority) if lane in active else None)
    last = [1, 1, 1]
    while sum(costs) < 400:
        lane, (_, urgent) = budget.choose(archive)
        assert last[lane] != urgent
        last[lane] = urgent
        duration = (.01, .5, 8.)[lane]
        budget.charge(lane, duration)
        costs[lane] += duration
    assert [t / sum(costs) for t in costs] == pytest.approx(budget.weights, abs=.02)
    active.clear()
    assert budget.choose(archive) is None
    active.add(2)
    for _ in range(30):
        assert budget.choose(archive)[0] == 2
        budget.charge(2, 8.)
    active.add(0)
    assert budget.choose(archive)[0] == 0


def put_photometry(source, phot):
    from broker.lsst_db import _compress_json
    n = len(phot["mjd"])
    source.db.execute("UPDATE lsst_alerts SET ra_deg=NULL,dec_deg=NULL,lc_blob=?,"
                      "n_valid_obs=?,n_dia_sources=?", (_compress_json(phot), n, n))
    source.db.commit()


def test_shortcut_requires_v2_and_a_flat_decision_for_every_prefix(tmp_path):
    from broker.replay_reuse import short_flat
    from pipeline.lsst.features_lsst_v2 import assess_lsst_detectability
    import numpy as np

    phot = dict(photometry(3), mjd=[60002, 60001, 60001], detected=[True] * 3,
                flux_fluxcal=[.5, .1, .2], point_dia_object_id=[OID] * 3)
    source = fake_store([OID])
    put_photometry(source, phot)
    with closing(replay_cache.ReplayArchive(tmp_path, "m")) as plain:
        asyncio.run(plain.scan(source))
        assert plain.prepared_part(source, plain.next_job(0, False)) is None
    with closing(replay_cache.ReplayArchive(tmp_path, replay_cache._V2Key("m"))) as archive:
        asyncio.run(archive.scan(source))
        job = archive.next_job(0, False)
        part = archive.prepared_part(source, job)
        assert [p["n_obs"] for p in part["points"]] == [2, 3]
        gate = assess_lsst_detectability(np.array([60001., 60001., 60002.]), np.ones(3, dtype=int),
                                         np.array([.1, .2, .5]), np.ones(3), np.ones(3, dtype=bool))
        assert part["points"][-1]["top_prob"] == round(gate["p_flat"], 5)
        assert all(p["is_flat"] for p in part["points"])
        archive.record(source, job, part, lsst_api._join_replay_pages)
        assert archive.load(OID, part["revision"], [60001., 60002.], "fresh")
        for changes in (dict(point_dia_object_id=[OID, "42", OID]), dict(detected=[True]),
                        dict(mjd=[60061, 60001, 60001]), dict(flux_fluxcal=[1., 500., -500.]),
                        dict(flux_err_fluxcal=[1., 0., 1.])):
            put_photometry(source, dict(phot, **changes))
            assert short_flat(replay_queue.snapshot(source, OID)) is None
            assert archive.prepared_part(source, job) is None


def test_append_reuses_only_compatible_pages_and_matches_cold_replay(tmp_path, monkeypatch):
    model = replay_cache._V2Key("m")
    source = fake_store([OID])
    phot = dict(photometry(1828), detected=[True] * 1828)
    with server(tmp_path, monkeypatch, phot, [], model=model) as client:
        fill(client)
    phot = dict(photometry(1829), detected=[True] * 1829)
    put_photometry(source, phot)
    root = tmp_path / "charts"
    calls = []
    with closing(replay_cache.ReplayArchive(root, model)) as archive:
        asyncio.run(archive.scan(source))
        with server(tmp_path, monkeypatch, phot, calls, model=model) as client:
            reused = 0
            while (job := archive.next_job(2, False)):
                part = archive.prepared_part(source, job)
                if part is None:
                    params = FIRST if not job["page"] else dict(page=job["page"], progressive=True,
                                                                revision=job["revision"])
                    part = client.get(URL, params=params).raise_for_status().json()
                else:
                    assert job["page"] > 0
                    reused += len(part["points"])
                    # Even a repair that keeps the number and dates of visits must force fresh scores.
                    edited = dict(phot, flux_fluxcal=[2.] + [5.] * 1828)
                    put_photometry(source, edited)
                    row = replay_queue.snapshot(source, OID)
                    updated = dict(job, source=replay_queue._source(row, model))
                    assert archive.prepared_part(source, updated) is None
                    put_photometry(source, phot)
                archive.record(source, job, part, lsst_api._join_replay_pages)
            assert reused > 1700 and reused + len(calls) == 1829
            result = client.get(URL, params=FIRST).raise_for_status().json()
    cold = tmp_path / "cold"
    cold.mkdir()
    with server(cold, monkeypatch, phot, [], model=model) as client:
        fill(client)
        reference = client.get(URL, params=FIRST).raise_for_status().json()
    result.pop("replay_scope")
    reference.pop("replay_scope")
    assert result == reference


def test_only_scoring_inputs_discard_prepared_replays(tmp_path, monkeypatch):
    """Status and ingestion code may change without computing every stored replay again."""
    pytest.importorskip("onnxruntime")
    from pathlib import Path
    from broker import lsst_coverage, lsst_db, lsst_scorer, lsst_sync, stream_check, tns_match
    from pipeline.lsst import features_lsst_v2
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "model.onnx").write_bytes(b"weights")
    scorer = SimpleNamespace(bundle_dir=bundle, info=lambda: {"bundle": "v1"})
    before = replay_cache.scorer_key(scorer, 1)

    def edited(module):
        copy = tmp_path / Path(module.__file__).name
        copy.write_bytes(Path(module.__file__).read_bytes() + b"# edited")
        with monkeypatch.context() as patch:
            patch.setattr(module, "__file__", str(copy))
            return replay_cache.scorer_key(scorer, 1)

    for module in (stream_check, lsst_coverage, lsst_db, lsst_sync):
        assert edited(module) == before
    for module in (lsst_api, lsst_scorer, tns_match, features_lsst_v2):
        assert edited(module) != before
    (bundle / "model.onnx").write_bytes(b"other weights")
    assert replay_cache.scorer_key(scorer, 1) != before
