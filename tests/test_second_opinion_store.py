"""The auxiliary opinion is optional, tied to an input snapshot and never a primary score."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import csv
import json
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from broker import lsst_api
from broker.lsst_db import LSSTAlertStore
from broker.second_opinion import MICROLENSING, SUPERNOVA, VERSION


BASE = "/api/v1/lsst"
OID = "313976545432567829"
READY = dict(state="ready", model=VERSION, category="Supernova", category_prob=.85, best_guess="SNII",
             facts={"nights": 4}, probabilities={"SNII": .85, "AGN": .15}, set_95=["Transient", "AGN"],
             latest_mjd=61401.)
UNAVAILABLE = dict(state="not_possible", model=VERSION, reason="insufficient_detections", latest_mjd=None)


def seed(db, oid=OID, n=10, epoch=61400., label="SNIa", stage="v9.1", **meta):
    score = dict(n_valid_obs=n, top_class=label, top_prob=.6, probabilities={label: .6, "SNII": .3, "TDE": .1},
                 top_class_plasticc="uLens-Single", top_prob_plasticc=.6,
                 probabilities_plasticc={"uLens-Single": .6, "uLens-Binary": .25, "AGN": .15},
                 conformal_set_95=[label], conformal_set_size=1, conformal_set_95_plasticc=["uLens-Single"],
                 superclass_probabilities={}, epistemic_jsd=0, mahalanobis_norm_score=1.3,
                 is_ood_95=False, is_ood_99=False, is_class99_anomaly_candidate=False)
    live = dict(ra=10., dec=-15., latest_mjd=epoch, n_dia_sources=n)
    db.upsert_alert(oid, score, {**live, **meta}, model_stage=stage)


@pytest.fixture
def db():
    with closing(LSSTAlertStore(":memory:")) as store:
        yield store


def detail(db, oid=OID):
    return db.get_alert(oid, with_opinion=True)


def test_shared_categories():
    from broker.second_opinion import stage
    assert stage.SUPERNOVA == SUPERNOVA and stage.MICROLENSING == MICROLENSING
    assert all(stage.CATEGORY[k] == "Supernova" for k in SUPERNOVA)
    assert all(stage.CATEGORY[k] == "Microlensing" for k in MICROLENSING)


def test_only_fresh_visible_sky_scores_in_queue_and_detail(db):
    seed(db, n=4)
    for i, params in enumerate([dict(n=1), dict(n=2), dict(n=3), dict(stage="v2.1"),
                                dict(stage="v9.1-base"), dict(label="Flat"), dict(ra=None),
                                dict(dec=-91), dict(ra=360), dict(epoch=None)], start=1):
        seed(db, str(i), **params)
        assert "second_opinion" not in detail(db, str(i))
    for bad_id in ("ANT-locus", "000", "9" * 31):
        seed(db, bad_id)
        assert "second_opinion" not in detail(db, bad_id)
    seed(db, "999")
    db._exec_write(lambda c: c.execute("UPDATE lsst_alerts SET enriched_mjd=latest_mjd-1 WHERE dia_object_id='999'"))
    assert "second_opinion" not in detail(db, "999")
    row, = db.pending_second_opinions(100, 1)
    assert (row["oid"], row["top_class"], row["model_stage"], row["n_valid_obs"]) == (OID, "SNIa", "v9.1", 4)
    assert json.loads(row["live"]) == db.get_alert(OID)["probabilities"]
    assert detail(db)["second_opinion"] == {"state": "waiting"}


def test_queue_reads_both_ends_and_honours_backoff(db):
    for i in range(1, 10):
        seed(db, str(i), epoch=61000. + i)
    rows = db.pending_second_opinions(4, 0)
    assert [r["oid"] for r in rows] == ["9", "8", "7", "1"]
    assert db.save_second_opinion(rows[0], None, "null", due=42, failures=1)
    assert db.pending_second_opinions(1, 41)[0]["oid"] == "8"
    retry, = db.pending_second_opinions(1, 42)
    assert retry["oid"] == "9" and retry["gaia"] == "null" and retry["failures"] == 1
    assert db.save_second_opinion(retry, UNAVAILABLE)
    assert detail(db, "9")["second_opinion"] == UNAVAILABLE
    assert "9" not in [r["oid"] for r in db.pending_second_opinions(100, 200)]


def test_primary_untouched_no_clobber_or_leaked_gaia(db):
    seed(db)
    before = db.get_alert(OID)
    row, = db.pending_second_opinions(1, 0)
    with pytest.raises(ValueError):
        db.save_second_opinion(row, dict(READY, category_prob=float("nan")))
    with pytest.raises(ValueError):
        db.save_second_opinion(row, dict(READY, model="unknown"))
    assert db.save_second_opinion(row, READY, '{"private":"cache"}')
    assert not db.save_second_opinion(row, None, due=30, failures=2)
    assert not db.save_second_opinion(row, UNAVAILABLE)
    assert detail(db) == dict(before, second_opinion=READY)
    assert db.get_alert(OID) == before
    assert db.pending_second_opinions(20, 400) == []
    db._exec_write(lambda c: c.execute("UPDATE lsst_alerts SET tns_name='AT 2026a'"))
    assert detail(db)["second_opinion"] == READY


@pytest.mark.parametrize("change", [
    "ra_deg=ra_deg+1", "dec_deg=dec_deg+1", "n_dia_sources=n_dia_sources+1", "n_valid_obs=3",
    "n_forced_sources=n_forced_sources+1", "top_class_sky='AGN'", "probs_sky_json='{}'", "top_prob_sky=0.5",
    "latest_mjd=latest_mjd+1", "enriched_mjd=NULL", "model_stage='v9.1-base'",
])
def test_legacy_writer_invalidates_answer_and_rejects_inflight_jobs(tmp_path, change):
    path = tmp_path / "rubin.db"
    with closing(LSSTAlertStore(path)) as store:
        seed(store)
        row, = store.pending_second_opinions(1, 0)
        assert store.save_second_opinion(row, READY, "null")
        with closing(sqlite3.connect(path)) as legacy, legacy:
            legacy.execute(f"UPDATE lsst_alerts SET {change}")
        assert not store.save_second_opinion(row, READY)
        assert store.count_alerts(sn_agreement=True) == 0
        assert (detail(store).get("second_opinion") or {}).get("state") != "ready"
        for pending in store.pending_second_opinions(1, 0):
            assert pending["gaia"] == (None if "deg" in change else "null")


def test_legacy_delete_and_replace_do_not_leave_answers(db):
    seed(db)
    for operation in ("INSERT OR REPLACE INTO lsst_alerts SELECT * FROM lsst_alerts", "DELETE FROM lsst_alerts"):
        row, = db.pending_second_opinions(1, 0)
        assert db.save_second_opinion(row, READY)
        db._exec_write(lambda c: c.execute(operation))
        assert db._exec_read(lambda c: c.execute("SELECT COUNT(*) FROM lsst_second_opinion").fetchone()[0]) == 0


def test_concurrent_schema_upgrade_keeps_primary_table(tmp_path):
    path = tmp_path / "rubin.db"
    with closing(LSSTAlertStore(path)) as store:
        seed(store)
        before = store.get_alert(OID)
        store._exec_write(lambda c: c.execute("DROP TABLE lsst_second_opinion"))
    def open_store(_):
        with closing(LSSTAlertStore(path)) as store:
            assert store.get_alert(OID) == before
            assert detail(store)["second_opinion"]["state"] == "waiting"
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(open_store, range(4)))


@contextmanager
def site(tmp_path, monkeypatch, enabled):
    monkeypatch.setenv("BINML_LSST_SECOND_OPINION", "1" if enabled else "0")
    monkeypatch.setattr(lsst_api, "resolve_default_lsst_bundle_dir", lambda: None)
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path / "rubin.db", bundle_dir=None, require_admin=lambda _: None,
        compute_sem_getter=lambda: asyncio.Semaphore(1))
    app = FastAPI()
    app.include_router(router)
    with closing(store), TestClient(app) as client:
        yield client, store


def test_web_opt_in_and_questionable_candidates(tmp_path, monkeypatch):
    with site(tmp_path, monkeypatch, False) as (client, store):
        seed(store)
        row, = store.pending_second_opinions(1, 0)
        assert store.save_second_opinion(row, READY)
        assert not client.get(BASE + "/status").json()["second_opinion_enabled"]
        assert "second_opinion" not in client.get(f"{BASE}/alerts/{OID}").json()
        assert "second_opinion_category" not in client.get(BASE + "/alerts?dashboard=true").json()["alerts"][0]
        assert client.get(BASE + "/alerts?sn_agreement=true").status_code == 422
    with site(tmp_path, monkeypatch, True) as (client, store):
        assert client.get(BASE + "/status").json()["second_opinion_enabled"]
        assert client.get(f"{BASE}/alerts/{OID}").json()["second_opinion"] == READY
        for oid in ("1", "2", "3", "4"):
            seed(store, oid, label="AGN" if oid == "2" else "SNIa")
        for row in store.pending_second_opinions(10, 0):
            if row["oid"] == "3":
                continue
            answer = UNAVAILABLE if row["oid"] == "4" else dict(READY, category="AGN") if row["oid"] == "1" else READY
            assert store.save_second_opinion(row, answer)
        assert client.get(BASE + "/alerts/3").json()["second_opinion"]["state"] == "waiting"
        assert client.get(BASE + "/alerts/4").json()["second_opinion"] == UNAVAILABLE
        params = dict(dashboard=True, sn_agreement=True, search="10.0 -15.0", limit=1)
        for compact in (False, True):
            result = client.get(BASE + "/alerts", params=dict(params, compact=compact)).json()
            assert result["total"] == result["count"] == 1
            row, = result["alerts"]
            assert row["dia_object_id"] == OID
            assert row["second_opinion_category"] == "Supernova" and "second_opinion" not in row
            assert row["display_class"] == "SNIa" and row["top_prob"] == .6
            assert row["display_category_prob"] == pytest.approx(.9)
        csv_rows = client.get(BASE + "/alerts.csv", params=params).text.splitlines()
        exported, = csv.DictReader(csv_rows[1:])
        assert exported["dia_object_id"] == OID and exported["second_opinion_category"] == "Supernova"
        feed = client.get(BASE + "/feeds/alerts.atom?sn_agreement=true").text
        assert OID in feed and feed.count("<entry>") == 1
        for route in ("/alerts", "/alerts.csv", "/feeds/alerts.atom"):
            assert client.get(BASE + route + "?sn_agreement=true&prior_mode=balanced").status_code == 422
        rows = client.get(BASE + "/alerts?dashboard=true&compact=true&prior_mode=plasticc").json()["alerts"]
        assert all(r["display_category_prob"] == pytest.approx(.85) and "second_opinion_category" not in r for r in rows)


def test_opinion_yields_to_another_database_writer(tmp_path):
    path = str(tmp_path / "busy.db")
    with closing(LSSTAlertStore(path)) as store, closing(sqlite3.connect(path)) as writer:
        seed(store)
        row, = store.pending_second_opinions(1, 0)
        writer.execute("BEGIN IMMEDIATE")
        assert not store.save_second_opinion(row, READY)
        writer.rollback()
        assert store.pending_second_opinions(1, 0) == [row]
        assert store.save_second_opinion(row, READY)
        assert detail(store)["second_opinion"]["category"] == "Supernova"


def test_opinion_skips_a_busy_local_writer_but_reports_sql_errors(db):
    from concurrent.futures import ThreadPoolExecutor

    seed(db)
    row, = db.pending_second_opinions(1, 0)
    with ThreadPoolExecutor(max_workers=1) as pool, db._write_lock:
        assert pool.submit(db.save_second_opinion, row, READY).result(timeout=2) is False
    db._exec_write(lambda c: c.execute("DROP TABLE lsst_second_opinion"))
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        db.save_second_opinion(row, READY)
