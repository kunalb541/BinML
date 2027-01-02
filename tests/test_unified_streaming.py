"""Tests for Unified Full-Stream Rubin/LSST & Roman GBTDS upgrades (Phases 1-3)."""
from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np
import pytest

from broker.api import create_app
from broker.config import BrokerConfig
from broker.db import BrokerDB
from broker.engine import BrokerEngine
from broker.ingest.antares_lsst import (
    _build_antares_es_query,
    fetch_antares_lsst_loci,
)
from broker.ingest.fink_lsst import fetch_fink_objects_batch
from broker.ingest.kafka_lsst import (
    RubinKafkaIngestor,
    decode_lsst_kafka_payload,
    packet_to_lsst_tok,
)
from broker.lsst_db import LSSTAlertStore
from broker.lsst_enrichment import enrich_batch_sync
from broker.roman_v2_scorer import OnnxRomanV2Scorer, tokenize_roman_v2_bands
from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2
from pipeline.v2.classes_v2 import CLASS_NAMES_V2


def _make_v2_score(top_cls: str = "SNIa", top_p: float = 0.88, stage: str = "v2.1", n_obs: int = 8):
    rem = (1.0 - top_p) / max(len(CLASS_NAMES_LSST_V2) - 1, 1)
    probs = {c: (top_p if c == top_cls else round(rem, 6)) for c in CLASS_NAMES_LSST_V2}
    return {
        "model_stage": stage,
        "n_valid_obs": n_obs,
        "top_class": top_cls,
        "top_prob": top_p,
        "top_class_plasticc": top_cls,
        "top_prob_plasticc": top_p,
        "probabilities": probs,
        "probabilities_plasticc": probs,
        "superclass_probabilities": {
            "Transients": top_p if top_cls == "SNIa" else rem,
            "Periodic": 0.02,
            "Eruptive": 0.02,
            "AGN": 0.02,
            "Microlensing": 0.02,
        },
        "conformal_set_95": [top_cls],
        "conformal_set_size": 1,
        "conformal_set_95_plasticc": [top_cls],
        "mahalanobis_norm_score": 0.42,
        "is_ood_95": False,
        "is_ood_99": False,
        "epistemic_jsd": 0.015,
        "is_class99_anomaly_candidate": False,
    }


def _make_phot(mjds):
    return {
        "mjd": list(mjds),
        "band": ["r"] * len(mjds),
        "flux_fluxcal": [100.0 + 10.0 * i for i in range(len(mjds))],
        "flux_err_fluxcal": [4.0] * len(mjds),
        "detected": [True] * len(mjds),
        "latest_mjd": float(max(mjds)),
        "first_mjd": float(min(mjds)),
    }


def test_lsst_db_migration_and_v91_protection(tmp_path):
    db_file = tmp_path / "legacy_lsst.db"
    # Create legacy table without model_stage / enriched_mjd / enrich_json / source_broker
    con = sqlite3.connect(db_file)
    con.executescript(
        """
        CREATE TABLE lsst_alerts (
            dia_object_id TEXT PRIMARY KEY,
            ra_deg REAL, dec_deg REAL, latest_mjd REAL, first_mjd REAL,
            n_dia_sources INTEGER NOT NULL DEFAULT 0,
            n_forced_sources INTEGER NOT NULL DEFAULT 0,
            n_valid_obs INTEGER NOT NULL DEFAULT 0,
            fink_tag TEXT DEFAULT '',
            hostgal_photoz REAL, hostgal_photoz_err REAL,
            tns_name TEXT, tns_type TEXT, simbad_otype TEXT, vsx_type TEXT,
            gaia_name TEXT, fink_snn_score REAL, fink_main_label TEXT,
            top_class_sky TEXT NOT NULL, top_prob_sky REAL NOT NULL,
            top_class_pl TEXT NOT NULL, top_prob_pl REAL NOT NULL,
            probs_sky_json TEXT NOT NULL, probs_pl_json TEXT NOT NULL,
            superclass_sky_json TEXT NOT NULL,
            conformal_set_sky_json TEXT NOT NULL,
            conformal_set_size_sky INTEGER NOT NULL DEFAULT 0,
            conformal_set_pl_json TEXT NOT NULL,
            mahalanobis_norm REAL NOT NULL DEFAULT 0.0,
            is_ood_95 INTEGER NOT NULL DEFAULT 0,
            is_ood_99 INTEGER NOT NULL DEFAULT 0,
            epistemic_jsd REAL NOT NULL DEFAULT 0.0,
            is_class99_anomaly INTEGER NOT NULL DEFAULT 0,
            lc_blob BLOB,
            updated_at TEXT NOT NULL
        );
        """
    )
    con.commit()
    con.close()

    store = LSSTAlertStore(str(db_file))
    try:
        cols = {r[1] for r in store._connect_rw().execute("PRAGMA table_info(lsst_alerts)").fetchall()}
        assert {"model_stage", "enriched_mjd", "enrich_json", "source_broker"} <= cols

        oid = "170019717277810782"
        store.upsert_alert(
            oid,
            _make_v2_score("SNII", 0.72, stage="v2.1", n_obs=6),
            {"ra": 180.0, "dec": -15.0, "latest_mjd": 61389.0, "first_mjd": 61380.0, "n_dia_sources": 6},
            _make_phot([61380.0, 61389.0]),
            fink_tag="antares:young_rubin_transients",
        )
        need = store.list_alerts_needing_enrichment(limit=10)
        assert [r["dia_object_id"] for r in need] == [oid]

        # Upgrade to Stage-B v9.1
        store.update_enrichment(
            oid,
            score=_make_v2_score("SNIa", 0.96, stage="v9.1", n_obs=6),
            model_stage="v9.1",
            enriched_mjd=61389.0,
            enrich_payload={"dia_object_id": oid, "matches": [], "v91_physics_refined": {"top_class": "SNIa", "top_prob": 0.96}},
            catalog_meta={"tns_name": "SN 2026test", "tns_type": "SN Ia"},
        )
        assert store.list_alerts_needing_enrichment(limit=10) == []

        # Re-polling Stage-A v2.1 at SAME MJD must NOT clobber v9.1 classification
        store.upsert_alert(
            oid,
            _make_v2_score("SNII", 0.75, stage="v2.1", n_obs=6),
            {"ra": 180.0, "dec": -15.0, "latest_mjd": 61389.0, "first_mjd": 61380.0, "n_dia_sources": 6},
            _make_phot([61380.0, 61389.0]),
            fink_tag="antares:young_rubin_transients",
        )
        cur = store.get_alert(oid)
        assert cur["top_class"] == "SNIa"
        assert cur["model_stage"] == "v9.1"
        assert cur["tns_name"] == "SN 2026test"
        assert cur["source_broker"] == "antares"

        # New photometry at newer MJD keeps v9.1 until Stage-B runs AND queues for re-enrichment
        store.upsert_alert(
            oid,
            _make_v2_score("SNII", 0.78, stage="v2.1", n_obs=7),
            {"ra": 180.0, "dec": -15.0, "latest_mjd": 61391.2, "first_mjd": 61380.0, "n_dia_sources": 7},
            _make_phot([61380.0, 61389.0, 61391.2]),
            fink_tag="antares:young_rubin_transients",
        )
        cur2 = store.get_alert(oid)
        assert cur2["top_class"] == "SNIa"
        assert cur2["n_valid_obs"] == 7
        assert [r["dia_object_id"] for r in store.list_alerts_needing_enrichment(limit=10)] == [oid]

        stats = store.summary_stats()
        assert stats["by_model_stage"]["v9.1"] == 1
        assert stats["by_source_broker"]["antares"] == 1
        assert store.get_enrich_payload(oid)["v91_physics_refined"]["top_class"] == "SNIa"
    finally:
        store.close()


def test_antares_mjd_slicing_and_solar_system_filter():
    q = _build_antares_es_query("rubin_all", mjd_lo=61370.0, mjd_hi=61384.0, mjd_lo_exclusive=True)
    must = q["query"]["bool"]["must"]
    assert {"exists": {"field": "properties.survey.lsst"}} in must
    assert {"range": {"properties.newest_alert_observation_time": {"gt": 61370.0, "lt": 61384.0}}} in must

    mock_cli = MagicMock()
    mock_resp = MagicMock()
    mock_resp.content = b"{}"
    mock_resp.json.return_value = {
        "meta": {"count": 12450},
        "data": [
            {
                "locus_id": "ANT2026ssonly",
                "properties": {
                    "newest_alert_id": "lsst:111",
                    "newest_alert_observation_time": 61382.5,
                    "survey": {"lsst": {"ss_object_id": "SS9991"}},
                },
            },
            {
                "locus_id": "ANT2026real",
                "properties": {
                    "newest_alert_id": "lsst:222",
                    "newest_alert_observation_time": 61381.0,
                    "survey": {"lsst": {"dia_object_id": "313875415088234498"}},
                },
            },
        ],
    }
    mock_cli.get.return_value = mock_resp

    meta_out = {}
    loci = fetch_antares_lsst_loci(
        "rubin_all",
        limit=10,
        client=mock_cli,
        mjd_lo=61370.0,
        mjd_hi=61384.0,
        skip_solar_system=True,
        out_meta=meta_out,
    )
    assert [l["locus_id"] for l in loci] == ["ANT2026real"]
    assert meta_out["es_total_hits"] == 12450
    assert meta_out["newest_mjd_seen"] == 61382.5
    assert meta_out["oldest_mjd_seen"] == 61381.0


def test_fink_batch_objects_and_stage_b_enrichment(monkeypatch):
    mock_cli = MagicMock()
    r1 = MagicMock()
    r1.status_code = 200
    r1.content = b"[]"
    r1.json.return_value = [{"r:diaObjectId": "170019717277810782", "r:r_psfFluxMean": 1200.0}]
    mock_cli.post.return_value = r1

    ids = ["170019717277810782"] + [str(1000 + i) for i in range(54)]
    res = fetch_fink_objects_batch(ids, client=mock_cli, chunk_size=50)
    assert mock_cli.post.call_count == 2
    assert "170019717277810782" in res

    store = LSSTAlertStore(":memory:")
    oid = "170019717277810782"
    store.upsert_alert(
        oid,
        _make_v2_score("SNII", 0.70, stage="v2.1", n_obs=8),
        {"ra": 150.0, "dec": 2.0, "latest_mjd": 61389.5, "first_mjd": 61380.0, "n_dia_sources": 8},
        _make_phot([61380.0, 61389.5]),
        fink_tag="antares:young_rubin_transients",
    )

    class _FakeMatcher:
        async def crossmatch_all(self, ra, dec):
            return ([{"catalog": "GAIA_DR3", "matched": False, "status": "error"}, {"catalog": "TNS", "matched": True, "match_name": "SN 2026abc", "otype": "SN Ia"}], "Matched TNS")

    fake_scorer = SimpleNamespace(
        is_v2=True,
        class_names=CLASS_NAMES_LSST_V2,
        v91_physics_fusion={"version": "v9.1-test"},
        v5_cutout_fusion=None,
        refine_with_catalogs=lambda p, **kw: None,
        refine_with_physics_v91=lambda p, **kw: {
            "version": "v9.1-test",
            "top_class": "SNIa",
            "top_prob": 0.945,
            "probabilities": {c: (0.945 if c == "SNIa" else 0.055 / 19.0) for c in CLASS_NAMES_LSST_V2},
            "conformal_set_95": ["SNIa"],
            "conformal_set_size": 1,
            "modalities_used": ["LC", "6-Band"],
            "physics": {"gal_b_deg": 45.0},
        },
    )
    monkeypatch.setattr("broker.lsst_enrichment.fetch_fink_objects_batch", lambda oids: {oid: {"r:diaObjectId": oid}})
    monkeypatch.setattr("broker.lsst_enrichment.fetch_antares_catalog_matches", lambda *a, **k: [])
    monkeypatch.setattr("broker.lsst_enrichment.fetch_fink_cutouts_and_sources_sync", lambda *a, **k: None)

    out = enrich_batch_sync(store, fake_scorer, _FakeMatcher(), batch_size=5, max_workers=1)
    assert out["upgraded"] == 1 and out["cutouts_used"] == 0
    assert out["catalog_unavailable"] == {"GAIA_DR3": 1}
    assert out["partial_catalog_rows"] == 1
    row = store.get_alert(oid)
    assert row["model_stage"] == "v9.1"
    assert row["top_class"] == "SNIa"
    assert row["tns_name"] == "SN 2026abc"
    store.close()


def test_kafka_lsst_decode_filter_and_commit_ordering(tmp_path):
    ss_pkt = {"diaSource": {"diaSourceId": 1, "ssObjectId": 999, "midpointMjdTai": 61389.0, "band": "r", "psfFlux": 500.0, "psfFluxErr": 10.0}}
    assert packet_to_lsst_tok(ss_pkt, skip_solar_system=True) is None

    scimma_pkt = {
        "diaObject": {"diaObjectId": 313875415088234498, "ra": 150.1, "dec": 2.2},
        "diaSource": {"diaSourceId": 10, "midpointMjdTai": 61389.1, "band": "r", "psfFlux": 1500.0, "psfFluxErr": 25.0},
        "prvDiaSources": [
            {"diaSourceId": 9, "midpointMjdTai": 61387.1, "band": "g", "psfFlux": 900.0, "psfFluxErr": 20.0},
        ],
    }
    raw_bytes = json.dumps(scimma_pkt).encode("utf-8")
    decoded = decode_lsst_kafka_payload(raw_bytes)
    assert decoded["diaObject"]["diaObjectId"] == 313875415088234498

    class _Msg:
        def __init__(self, val):
            self._val = val
        def error(self): return None
        def value(self): return self._val
        def topic(self): return "lsst-alerts"

    class _Consumer:
        def __init__(self, msgs):
            self._msgs = list(msgs)
            self.committed = 0
        def poll(self, timeout=1.0):
            return self._msgs.pop(0) if self._msgs else None
        def commit(self, asynchronous=False):
            self.committed += 1
        def close(self):
            pass

    store = LSSTAlertStore(":memory:")
    fake_scorer = SimpleNamespace(is_v2=True, score_batch=lambda toks: [_make_v2_score("SNIa", 0.91, n_obs=t["n_valid"]) for t in toks])
    consumer = _Consumer([_Msg(json.dumps(ss_pkt).encode()), _Msg(raw_bytes)])
    ing = RubinKafkaIngestor(
        bootstrap_servers="localhost:9092",
        topics=["lsst-alerts"],
        archive_dir=str(tmp_path),
        consumer=consumer,
    )
    res = ing.poll_once(store, fake_scorer, max_messages=10)
    assert res["consumed"] == 2
    assert res["skipped_solar_system"] == 1
    assert res["scored"] == 1
    assert consumer.committed == 1
    assert res["archived_path"] is not None
    row = store.get_alert("313875415088234498")
    assert row is not None and row["source_broker"] == "scimma"
    store.close()


def test_roman_v22_sidecar_and_db_api_exposure(tmp_path):
    # Without ONNX directory, sidecar is gracefully disabled
    off = OnnxRomanV2Scorer(bundle_dir=str(tmp_path / "missing_v2"))
    assert off.available is False

    # Tokenizer matches ModelConfigV6 shapes
    t = np.linspace(0.0, 20.0, 30)
    bands = {"F146": (t, np.full_like(t, 19.5), np.full_like(t, 0.02))}
    enc = tokenize_roman_v2_bands(bands)
    assert enc["f146"].shape == (1, 9, 1024)
    assert enc["f087"].shape == (1, 9, 96)
    assert enc["f213"].shape == (1, 9, 96)

    # Inject mock ONNX session producing 10-class logits + 16-D embeddings
    class _FakeInput:
        def __init__(self, name): self.name = name

    class _FakeSess:
        def get_inputs(self): return [_FakeInput("f146"), _FakeInput("f087"), _FakeInput("f213"), _FakeInput("meta")]
        def run(self, _, feed):
            logits = np.full((1, len(CLASS_NAMES_V2)), -2.0, dtype=np.float32)
            logits[0, 2] = 3.5  # FFP
            emb = np.zeros((1, 8), dtype=np.float32)
            return [logits, emb]

    v2 = OnnxRomanV2Scorer(bundle_dir=str(tmp_path / "missing_v2"))
    v2.init_from_components(
        sessions=[_FakeSess()],
        mahalanobis={"class_means": np.zeros((10, 8)).tolist(), "precision": np.eye(8).tolist(), "threshold_95": 5.0, "threshold_99": 10.0},
    )
    res_v2 = v2.score_one(bands)
    assert res_v2 is not None
    assert res_v2["top_class_v2"] == "FFP"
    assert set(res_v2["probabilities_v2"].keys()) == set(CLASS_NAMES_V2)

    from broker.ingest.rmdc26_replay import BulgeReplayIngestor

    cfg = BrokerConfig(db_path=str(tmp_path / "roman.db"), lsst_db_path=str(tmp_path / "lsst.db"), backend="torch", mode="replay", replay_n_events=6, lsst_auto_poll_minutes=0)
    ing = BulgeReplayIngestor(source="synthetic", n_events=6, seed=42)
    eng = BrokerEngine(cfg, ingestor=ing)
    eng.step_replay(step_days=10.0)
    oid = eng.db.query_alerts(limit=1)[0][0]["oid"]
    eng.db.upsert_roman_v2_score(oid, res_v2)

    app = create_app(eng)
    with TestClient(app) as cli:
        det = cli.get(f"/api/v1/alerts/{oid}").json()
        assert det["v2_score"]["top_class_v2"] == "FFP"
    eng.db.close()


def test_batch_readers_are_released_at_worker_exit(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    store = LSSTAlertStore(tmp_path / "lsst.db")
    db = BrokerDB(str(tmp_path / "roman.db"))
    try:
        def read(i):
            store.get_lightcurve(str(i))
            db.get_meta("current_day")
            barrier.wait(timeout=5)

        for _ in range(20):
            barrier = Barrier(3)
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(read, range(3)))
            assert not store._readers._live
            assert not db._readers._live
    finally:
        store.close()
        db.close()


def test_antares_resume_mid_page():
    rows = [{"locus_id": str(i), "properties": {"newest_alert_id": f"lsst:{i}"}} for i in range(95)]
    client = MagicMock()

    def page(url, params):
        start = params["offset"]
        resp = MagicMock(content=b"{}")
        resp.json.return_value = {"meta": {"count": len(rows)}, "data": rows[start:start + params["limit"]]}
        return resp

    client.get.side_effect = page
    meta = {}
    seen = []
    for _ in range(2):
        result = fetch_antares_lsst_loci("rubin_all", limit=60, client=client, skip_known={"other": 0},
                                         start_offset=meta.get("next_offset", 0), out_meta=meta)
        seen.extend(result)
        if len(seen) == 60:
            assert meta["next_offset"] == 60 and not meta["reached_end"]
    assert seen == rows
    assert meta["reached_end"] and meta["next_offset"] == 95


def test_stale_enrichment_and_stage_counts():
    store = LSSTAlertStore(":memory:")
    try:
        for oid in ("1", "2", "3"):
            store.upsert_alert(oid, _make_v2_score(), {"latest_mjd": 61390.0}, _make_phot([61390.0]))
        update = dict(score=_make_v2_score(), model_stage="v9.1")
        assert not store.update_enrichment("1", enriched_mjd=61389.0, **update)
        assert store.update_enrichment("2", enriched_mjd=61390.0, **update)
        update["model_stage"] = "v9.1-base"
        assert not store.update_enrichment("2", enriched_mjd=61390.0, **update)
        assert store.update_enrichment("3", enriched_mjd=61390.0, **update)
        assert store.summary_stats()["enrichment"] == {
            "with_photometry": 3, "pending": 0, "waiting_for_data": 1, "v91_current": 1, "fallback": 1,
        }
    finally:
        store.close()


def test_finished_backfill_stays_finished(monkeypatch):
    import threading
    from broker import lsst_sync

    store = LSSTAlertStore(":memory:")
    try:
        store.set_state(lsst_sync.CURSOR, {"done": True})
        head = MagicMock(return_value={"scored": 2, "errors": 0, "newest_mjd_seen": 61400})
        monkeypatch.setattr(lsst_sync, "poll_live_antares_lsst", head)
        monkeypatch.setattr(lsst_sync, "poll_live_fink_lsst", MagicMock(side_effect=TimeoutError))
        monkeypatch.setattr(lsst_sync, "enrich_batch_sync", lambda *a, **k: {"checked": 2, "upgraded": 1, "errors": 0})
        cycle = lsst_sync.sync_once(store, None, None, threading.Event(), 100)
        assert head.call_count == 1
        assert cycle["errors"] == 1 and cycle["stage_b"]["checked"] == 2
        assert store.get_state("last_sync_cycle") == cycle
        assert store.get_state(lsst_sync.CURSOR) == {"done": True}
    finally:
        store.close()


def test_dense_window_and_next_slice_share_a_boundary():
    from broker.lsst_sync import next_slice

    initial = dict(mjd_hi=61399.0, mjd_lo=61385.0, offset=600, done=False)
    dense = next_slice(initial, {"es_total_hits": 13000, "next_offset": 660})
    assert dense == dict(mjd_hi=61399.0, mjd_lo=61392.0, offset=0, done=False)
    page = next_slice(dense, {"next_offset": 64, "reached_end": False})
    assert page["offset"] == 64
    assert next_slice(page, {"reached_end": True})["mjd_hi"] == dense["mjd_lo"]


def test_xmatch_observes_new_worker_payload(tmp_path):
    import asyncio
    from fastapi import FastAPI
    from broker.lsst_api import build_lsst_router

    path = tmp_path / "shared.db"
    router, _, web = build_lsst_router(
        db_path=path, bundle_dir=tmp_path, require_admin=lambda _: None,
        compute_sem_getter=lambda: asyncio.Semaphore(2),
    )
    api = FastAPI()
    api.include_router(router)
    worker = LSSTAlertStore(path)
    oid = "170019717277810782"
    try:
        with TestClient(api) as client:
            for mjd in (61389.0, 61390.0):
                worker.upsert_alert(oid, _make_v2_score(), {"latest_mjd": mjd}, _make_phot([mjd]))
                assert worker.update_enrichment(
                    oid, score=_make_v2_score(), model_stage="v9.1", enriched_mjd=mjd,
                    enrich_payload={"matches": [], "summary": str(mjd)},
                )
                result = client.post(f"/api/v1/lsst/alerts/{oid}/xmatch")
                assert result.status_code == 200
                assert result.json()["summary"] == str(mjd)
    finally:
        worker.close()
        web.close()


def test_fusion_fairness_and_flat_recovery():
    store = LSSTAlertStore(":memory:")
    try:
        def insert(i, score, epoch):
            store.upsert_alert(str(i), score, {"latest_mjd": epoch, "ra": 12, "dec": 0}, _make_phot([epoch]))

        for i in range(10):
            insert(i, _make_v2_score(), 61000+i)
        flat = _make_v2_score("Flat")
        flat["probabilities"] = {"Flat": .95, "Active": .05}
        insert(10, flat, 61100)
        assert store.pending_enrichment_count() == 10
        assert store.summary_stats()["enrichment"]["waiting_for_data"] == 1
        assert [r["dia_object_id"] for r in store.list_alerts_needing_enrichment(4)] == ["9", "8", "7", "0"]
        assert store.update_enrichment("10", score=flat, model_stage="v9.1-base",
                                       enriched_mjd=61100, enrich_payload={"matches": []})
        insert(10, _make_v2_score(), 61099)
        assert store.get_alert("10")["top_class"] == "Flat"
        insert(10, _make_v2_score(n_obs=10), 61101)
        assert store.get_enrich_payload("10") is None
        assert store.get_alert("10")["model_stage"] == "v2.1"
        assert store.list_alerts_needing_enrichment(4)[0]["dia_object_id"] == "10"
        assert store.summary_stats()["enrichment"]["pending"] == 11
    finally:
        store.close()


def test_catalog_outage_bounded_and_reprobed(monkeypatch):
    import asyncio
    from collections import Counter
    from broker.catalogs import CatalogMatcher

    matcher = CatalogMatcher(max_concurrent=2)
    calls = Counter()
    active = 0
    peak = 0

    def query(name):
        async def lookup(client, ra, dec, sem):
            nonlocal active, peak
            async with sem:
                active += 1
                peak = max(peak, active)
                calls[name] += 1
                await asyncio.sleep(0)
                active -= 1
                return {"catalog": name, "status": "ok" if name == "GAIA_DR3" else "error",
                        "matched": False, "ra": ra}
        return lookup

    for method, name in (("query_simbad", "SIMBAD"), ("query_vsx", "VSX"), ("query_gaia_dr3", "GAIA_DR3")):
        monkeypatch.setattr(matcher, method, query(name))
    results = asyncio.run(matcher.crossmatch_batch([(i, 10) for i in range(20)]))
    assert calls == {"GAIA_DR3": 20, "VSX": 2, "SIMBAD": 1}
    assert peak == 2
    for i, (matches, summary) in enumerate(results):
        assert summary == "XMATCH_PARTIAL" and matches[2]["ra"] == i
    assert results[-1][0][0]["raw"]["deferred"]
    asyncio.run(matcher.crossmatch_batch([(42, 10)]))
    assert calls == {"GAIA_DR3": 21, "VSX": 3, "SIMBAD": 2}


def test_queue_pressure_limits_only_historical_import(monkeypatch):
    import threading
    from broker import lsst_sync
    store = LSSTAlertStore(":memory:")
    try:
        store.set_state(lsst_sync.CURSOR, dict(mjd_hi=61200, mjd_lo=61186, offset=10, done=False))
        monkeypatch.setattr(store, "pending_enrichment_count", lambda: 200)
        monkeypatch.setattr(lsst_sync, "SCAN_SECONDS", 0)  # Look at one page.
        pages = MagicMock(side_effect=[{"scored": 3, "errors": 0},
                                      {"scored": 5, "by_tag": {"rubin_all": 5}, "next_offset": 17, "errors": 0}])
        monkeypatch.setattr(lsst_sync, "poll_live_antares_lsst", pages)
        monkeypatch.setattr(lsst_sync, "poll_live_fink_lsst", lambda *a, **k: {"scored": 2})
        monkeypatch.setattr(lsst_sync, "enrich_batch_sync", lambda *a, **k: {"errors": 0})
        cycle = lsst_sync.sync_once(store, SimpleNamespace(v91_physics_fusion=True), None, threading.Event(), 1000)
        assert [c.kwargs["max_total"] for c in pages.call_args_list] == [90, 5]
        assert store.get_state(lsst_sync.CURSOR)["offset"] == 17
        assert cycle["pending_after"] == 200
    finally:
        store.close()


def test_catalog_recovery_uses_actual_distance_and_respects_direct_results():
    from broker.lsst_enrichment import parse_antares_catalog_items, _merge_alternatives
    ra, dec = 150.52727884668784, 1.3757057040356528
    near = dict(catalog_name="gaia_dr3_gaia_source", ra=150.52728542136668, dec=1.3757118013105039,
                radius=1.008, properties=dict(source_id=3835945178796313728, phot_g_mean_mag=16.402134,
                                             phot_variable_flag="VARIABLE", parallax=0.025291))
    vsx = dict(catalog_name="vsx", ra=150.52728, dec=1.37576, radius=1.008,
               properties=dict(name="FASTT 451", type="RRAB", period="0.72892"))
    wide = dict(near, ra=ra+0.01, properties=dict(source_id=123, phot_g_mean_mag=14))
    cats = parse_antares_catalog_items([wide, vsx, near], (ra, dec))
    assert cats[0]["sep_arcsec"] == .032
    errors = [dict(catalog=k, matched=False, status="error") for k in ("GAIA_DR3", "VSX")]
    (gaia, star), summary = _merge_alternatives(errors, "XMATCH_PARTIAL", cats)
    assert gaia["provider"] == "ANTARES" and gaia["raw"]["source_id"] == "3835945178796313728"
    assert gaia["mag_g"] == 16.402 and gaia["parallax_mas"] == .0253 and gaia["is_var"]
    assert star["period_days"] == .72892 and summary.startswith("VSX:RRAB")
    assert all("_alternative" not in c for c in cats)
    direct = [dict(errors[0], status="ok")]
    assert _merge_alternatives(direct, "UNCATALOGUED", parse_antares_catalog_items([near], (ra, dec)))[0] == direct
    assert _merge_alternatives(errors, "", parse_antares_catalog_items([wide], (ra, dec)))[0] == errors
    assert parse_antares_catalog_items([near])[0]["sep_arcsec"] is None
    assert parse_antares_catalog_items([dict(near, extra={"separation": .22})])[0]["sep_arcsec"] == .22


@pytest.fixture
def retry_store(tmp_path):
    db = LSSTAlertStore(tmp_path / "retry.db")
    try:
        yield db
    finally:
        db.close()


def _queue_test_object(db, oid="1", coords=(11, 22), sources=("GAIA_DR3",), legacy=False):
    x, y = coords
    db.upsert_alert(oid, _make_v2_score(), {"latest_mjd": 61000, "ra": x, "dec": y,
                                          "fink_main_label": "ANTARES:ANT2020gkgyq"}, _make_phot([61000]))
    payload = {"dia_object_id": oid, "ra_deg": x, "dec_deg": y, "summary": "XMATCH_PARTIAL",
               "matches": [{"catalog": s, "matched": False, "status": "error"} for s in sources],
               "antares_catalogs": [{"catalog": "gaia_dr3_gaia_source"}] if legacy else [],
               "v91_physics_refined": {"top_class": "SNIa", "catalogs_used": []}}
    assert db.update_enrichment(oid, score=_make_v2_score(), model_stage="v9.1",
                                enriched_mjd=61000, enrich_payload=payload)
    db._exec_write(lambda c: c.execute("UPDATE lsst_catalog_retry SET due=0"))


def test_repair_after_restart_never_rescores(retry_store, monkeypatch):
    import threading
    from broker import lsst_retries as retry

    db = retry_store
    _queue_test_object(db, sources=("GAIA_DR3", "SIMBAD"))
    db._exec_write(lambda c: c.execute("DELETE FROM lsst_catalog_retry"))
    original = db.get_alert("1")
    async def lookup(_, jobs, budget):
        assert [j["catalog"] for j in jobs] == ["GAIA_DR3"]
        return {("1", "GAIA_DR3"): dict(catalog="GAIA_DR3", status="ok", matched=True, match_name="Gaia DR3 42")}
    monkeypatch.setattr(retry, "_lookup", lookup)
    with_db = LSSTAlertStore(db.db_path)
    try:
        stats = retry.retry_during_idle(with_db, None, {}, threading.Event())
    finally:
        with_db.close()
    assert stats["last"]["repaired"] == stats["repaired_total"] == 1
    assert stats["queued"] == {"SIMBAD": 1, "GAIA_DR3": 0, "VSX": 0}
    current = db.get_alert("1")
    assert current["gaia_name"] == "Gaia DR3 42"
    for field in ("model_stage", "probabilities", "top_prob", "latest_mjd", "enriched_mjd"):
        assert current[field] == original[field]
    payload = db.get_enrich_payload("1")
    assert payload["v91_physics_refined"]["catalogs_used"] == []
    assert payload["matches"][0]["post_score"]
    assert payload["matches"][1]["status"] == "error"


@pytest.mark.parametrize("race", ["coords", "newer", "manual"])
def test_retry_loses_to_new_data_or_manual_refresh(retry_store, race):
    from broker import lsst_retries as retry

    db = retry_store
    _queue_test_object(db)
    jobs = db._exec_read(lambda c: retry._select(c, {}, {}, 1))
    assert len(jobs) == 1
    if race == "manual":
        assert db.update_enrichment("1", score=_make_v2_score(), model_stage="v9.1", enriched_mjd=61000,
                                    enrich_payload={"summary": "manual result", "matches": []})
    else:
        mjd = 61001 if race == "newer" else 61000
        db.upsert_alert("1", _make_v2_score(), {"ra": 55 if race == "coords" else 11,
                                               "dec": 22, "latest_mjd": mjd}, _make_phot([mjd]))
    current = db.get_enrich_payload("1")
    repaired = {("1", "GAIA_DR3"): dict(catalog="GAIA_DR3", status="ok", matched=False)}
    out = db._exec_write(lambda c: retry._save(c, jobs, repaired, 10))
    assert out["stale"] == 1 and not out["repaired"]
    assert db.get_enrich_payload("1") == current
    assert not db._exec_read(lambda c: retry._select(c, {}, {}, 10000))


def test_per_catalog_retry_backoff_and_outage(retry_store, monkeypatch):
    import threading
    from broker import lsst_retries as retry
    db = retry_store
    _queue_test_object(db)
    stopped = threading.Event()
    down = {"checked": 20, "catalog_unavailable": {"GAIA_DR3": 20}}
    out = retry.retry_during_idle(db, None, down, stopped)
    assert out["queued"]["GAIA_DR3"] == 1 and out["last"]["attempted"] == 0
    async def no_results(*args):
        return {}
    monkeypatch.setattr(retry, "_lookup", no_results)
    assert retry.retry_during_idle(db, None, {}, stopped)["last"]["failed"] == 1
    assert not retry.retry_during_idle(db, None, {}, stopped)["last"]["attempted"]
    assert db.get_enrich_payload("1")["matches"][0]["status"] == "error"
    q = db._exec_read(lambda c: c.execute("select failures,due from lsst_catalog_retry").fetchone())
    assert q["failures"] == 1 and q["due"] > retry.time.time()


def test_legacy_coordinate_recovery_during_outage(retry_store, monkeypatch):
    import threading
    from broker import lsst_retries as retry, lsst_enrichment as en

    db = retry_store
    _queue_test_object(db, legacy=True)
    async def retrieve(locus_id, *, coords):
        assert coords == (11, 22) and locus_id == "ANT2020gkgyq"
        return en.parse_antares_catalog_items([
            dict(ra=11.00001, dec=22, catalog_name="gaia_dr3_gaia_source",
                 properties={"source_id": "1234567890123456789", "phot_g_mean_mag": 20})], coords)
    monkeypatch.setattr(en, "fetch_antares_catalog_matches_async", retrieve)
    down = {"checked": 20, "catalog_unavailable": {"GAIA_DR3": 20}}
    out = retry.retry_during_idle(db, None, down, threading.Event())
    assert out["last"]["repaired"] == 1
    assert db.get_enrich_payload("1")["matches"][0]["provider"] == "ANTARES"


def test_bounded_retry_timeout_leaves_failures_queued(retry_store, monkeypatch):
    import asyncio
    import threading
    from broker import gaia_batch, lsst_retries as retry

    db = retry_store
    for i in range(12):
        _queue_test_object(db, str(i))
    async def timeout(client, coords):
        await asyncio.sleep(60)
    monkeypatch.setattr(gaia_batch, "query_gaia_batch", timeout)
    out = retry.retry_during_idle(db, None, {}, threading.Event(), budget_s=.2)
    assert out["queued"]["GAIA_DR3"] == 12
    assert out["last"]["failed"] == 10
    assert out["last"]["elapsed_seconds"] < 2


def test_circuit_breaker_reopens(monkeypatch):
    import asyncio
    from broker.catalogs import CatalogMatcher

    matcher = CatalogMatcher()
    real = matcher.crossmatch_batch
    calls = []
    async def down(client, ra, dec, sem):
        calls.append(ra)
        return {"catalog": "GAIA_DR3", "matched": False, "status": "error"}
    for method in ("query_simbad", "query_vsx", "query_gaia_dr3"):
        monkeypatch.setattr(matcher, method, down)
    for _ in range(3):
        asyncio.run(real([(1, 2)]))
    assert len(calls) == 6
    matcher._batch_outages = {k: (v[0], 0) for k, v in matcher._batch_outages.items()}
    asyncio.run(real([(1, 2)]))
    assert len(calls) == 9


def test_alternate_success_cannot_mask_direct_catalog_failure(retry_store, monkeypatch):
    import threading
    from broker import lsst_retries as retry
    db = retry_store
    for i in range(4):
        _queue_test_object(db, str(i), legacy=i == 0)

    async def partial(_, jobs, budget):
        assert len(jobs) == 4
        return {("0", "GAIA_DR3"): dict(catalog="GAIA_DR3", status="ok", provider="ANTARES",
                                        matched=True, match_name="Gaia DR3 42")}
    monkeypatch.setattr(retry, "_lookup", partial)
    started = int(retry.time.time())
    stats = retry.retry_during_idle(db, None, {}, threading.Event())
    assert stats["last"]["repaired"] == 1 and stats["last"]["failed"] == 3
    state = db.get_state("catalog_retry_scheduler")
    assert state["resume_at"]["GAIA_DR3"] >= started + 300
    assert state["single_gaia"]
    jobs = db._exec_read(lambda c: retry._select(c, state, {}, started + 600))
    assert len(jobs) == 1 and jobs[0]["via_antares"] == 0


def test_scheduled_catalogs_repair_and_reuse_legacy_snapshot(retry_store, monkeypatch):
    import asyncio
    from broker import lsst_bulk as bulk
    db = retry_store
    _queue_test_object(db, sources=("GAIA_DR3", "VSX", "SIMBAD"))
    original = db.get_alert("1")
    events = []

    async def gaia(client, coords, timeout_s):
        events.append(("gaia", len(coords)))
        return [dict(status="ok", catalog="GAIA_DR3", matched=False)] * len(coords)

    async def submit(client, coords):
        events.append(("submit", len(coords)))
        return "private-id"

    async def poll(client, job, coords):
        assert job == "private-id" and coords == [(11, 22)]
        return "completed", [dict(status="ok", catalog="SIMBAD", provider="SIMBAD Harvard", matched=False)]

    async def cleanup(client, job):
        events.append(("cleanup", job))

    async def fetch(client, x, y):
        events.append(("tile", (x, y)))
        return {"version": "2026-10-18", "rows": [["133", "V", 11, 22, "RRAB", 0.72]]}

    async def direct(*args):
        return dict(catalog="VSX", status="error", matched=False)

    for method, fn in (("query_gaia_async", gaia), ("submit_simbad", submit), ("poll_simbad", poll),
                       ("delete_simbad", cleanup), ("fetch_tile", fetch)):
        monkeypatch.setattr(bulk, method, fn)
    matcher = SimpleNamespace(query_vsx=direct)
    live = [(11.00001, 22)]
    result, jobs = asyncio.run(bulk.scheduled_catalogs(db, matcher, live))
    assert len(result) == 1
    assert jobs["SIMBAD"]["state"] == "submitted"
    assert "private-id" not in str(jobs)
    assert result[0][0][1]["provider"] == "VizieR VSX"
    assert ("gaia", 2) in events
    result, jobs = asyncio.run(bulk.scheduled_catalogs(db, matcher, live))
    assert jobs["SIMBAD"]["repaired"] == 1
    assert events.count(("tile", (11, 23))) == 1
    assert ("cleanup", "private-id") in events
    assert db.get_alert("1")["probabilities"] == original["probabilities"]


def test_simbad_recovery_rejects_stale_coordinates(retry_store, monkeypatch):
    import asyncio
    from broker import lsst_bulk as bulk
    db = retry_store
    _queue_test_object(db, sources=("SIMBAD",))
    db.set_state(bulk._SIM_JOB, {"id": "old", "created": 1, "targets": [["1", 12, 22, 61000]]})
    async def poll(*args):
        return "completed", [dict(status="ok", catalog="SIMBAD", matched=False)]
    async def remove(*args):
        pass
    monkeypatch.setattr(bulk, "poll_simbad", poll)
    monkeypatch.setattr(bulk, "delete_simbad", remove)
    _, stats = asyncio.run(bulk._simbad(db, None, [], 45))
    assert stats["repaired"] == 0 and db.get_enrich_payload("1")["matches"][0]["status"] == "error"
    assert db.get_state(bulk._SIM_JOB) == {}


def test_concurrent_catalog_repairs_merge_without_rescoring(retry_store):
    from broker import lsst_bulk as bulk

    db = retry_store
    _queue_test_object(db, sources=("GAIA_DR3", "VSX", "SIMBAD"))
    original = db.get_alert("1")
    db._exec_write(lambda c: c.execute("UPDATE lsst_catalog_retry SET archive_due=0"))
    requests = [bulk._due(db, cat, 1, archive=(cat == "VSX")) for cat in ("GAIA_DR3", "VSX", "SIMBAD")]
    for jobs in requests:
        name = jobs[0]["catalog"]
        assert bulk._apply(db, jobs, [dict(catalog=name, status="ok", matched=True,
                                           otype="EA", match_name="Counterpart")]) == 1
    assert not db._exec_read(lambda c: c.execute("SELECT * FROM lsst_catalog_retry").fetchall())
    assert all(m["matched"] and m["post_score"] for m in db.get_enrich_payload("1")["matches"])
    assert db.get_alert("1")["probabilities"] == original["probabilities"]
    # Late duplicate results are ignored.
    assert bulk._apply(db, requests[0], [dict(catalog="GAIA_DR3", status="ok", matched=False)]) == 0


def test_bulk_results_yield_to_manual_refresh(retry_store):
    from broker import lsst_bulk as bulk
    db = retry_store
    _queue_test_object(db, sources=("SIMBAD",))
    jobs = bulk._due(db, "SIMBAD", 1)
    refreshed = db.get_enrich_payload("1")
    refreshed["v91_physics_refined"]["top_class"] = "EB"
    db.update_enrichment("1", score=_make_v2_score("EB"), model_stage="v9.1",
                         enriched_mjd=61000, enrich_payload=refreshed)
    assert bulk._apply(db, jobs, [dict(catalog="SIMBAD", status="ok", matched=False)]) == 0
    assert db.get_enrich_payload("1")["matches"][0]["status"] == "error"


def test_simbad_rotates_failed_jobs_and_keeps_other_providers(retry_store, monkeypatch):
    import asyncio
    import time
    from broker import lsst_bulk as bulk

    db = retry_store
    for i in range(15):
        _queue_test_object(db, oid=str(i), coords=(11 + i, 22), sources=("SIMBAD", "GAIA_DR3"))
    db.set_state(bulk._SIM_JOB, {"size": 10})
    seen = []
    async def fail(client, coords):
        seen.append(coords)
        return None
    monkeypatch.setattr(bulk, "submit_simbad", fail)
    now = int(time.time())
    _, stats = asyncio.run(bulk._simbad(db, None, [], now))
    assert stats["rotated"] == 10
    assert asyncio.run(bulk._simbad(db, None, [], now+1))[1]["state"] == "cooldown"
    _, stats = asyncio.run(bulk._simbad(db, None, [], now+301))
    assert stats["rotated"] == 5 and not set(seen[0]).intersection(seen[1])
    assert len(bulk._due(db, "GAIA_DR3", 20)) == 15
    assert not bulk._due(db, "SIMBAD", 20)
    assert db.get_enrich_payload("1")["matches"][0]["status"] == "error"


@pytest.mark.parametrize("expired", [True, False])
def test_simbad_terminal_failure_requeues_only_unchanged_targets(retry_store, monkeypatch, expired):
    import asyncio
    import time
    from broker import lsst_bulk as bulk
    db = retry_store
    _queue_test_object(db, sources=("SIMBAD",))
    _queue_test_object(db, oid="2", sources=("SIMBAD",))
    now = int(time.time())
    db.set_state(bulk._SIM_JOB, {"id": "job", "created": now - (1801 if expired else 10),
                               "targets": [["1", 11, 22, 61000], ["2", 11, 23, 61000]]})
    removed = []
    async def fail(*args):
        assert not expired
        return "failed", []
    async def delete(client, name):
        removed.append(name)
    monkeypatch.setattr(bulk, "poll_simbad", fail)
    monkeypatch.setattr(bulk, "delete_simbad", delete)
    _, stats = asyncio.run(bulk._simbad(db, None, [], now))
    assert stats["rotated"] == 1 and removed == ["job"]
    assert db.get_state(bulk._SIM_JOB) == {"until": now+300, "size": 40}
    assert [j["oid"] for j in bulk._due(db, "SIMBAD", 80)] == ["2"]


def test_vsx_archive_never_blocks_direct_probe_on_idle_cycle(retry_store, monkeypatch):
    import asyncio
    import time
    from broker import lsst_bulk as bulk, lsst_retries as retry
    db = retry_store
    _queue_test_object(db, sources=("VSX",))
    db._exec_write(lambda c: c.execute("UPDATE lsst_catalog_retry SET archive_due=0"))
    async def empty(*args):
        return dict(version="2026-10-18", rows=[])
    monkeypatch.setattr(bulk, "fetch_tile", empty)
    now = int(time.time())
    _, stats = asyncio.run(bulk._vsx(db, None, None, [], now))
    assert not stats["direct_ok"] and stats["direct_ready"]
    assert not bulk._due(db, "VSX", 1, archive=True)
    assert db.get_enrich_payload("1")["matches"][0]["status"] == "error"
    stage = {"catalog_jobs": {"VSX": stats}}
    assert len(db._exec_read(lambda c: retry._select(c, {}, stage, now))) == 1
    db.set_state("vsx_direct_after", now + 900)
    _, stats = asyncio.run(bulk._vsx(db, None, None, [], now))
    assert not stats["direct_ready"]
    assert not db._exec_read(lambda c: retry._select(c, {}, {"catalog_jobs": {"VSX": stats}}, now))


def test_archive_retry_migration_is_idempotent_and_preserves_backoff(tmp_path):
    from contextlib import closing
    import sqlite3
    import time
    path = tmp_path / "legacy.db"
    now = int(time.time())
    with sqlite3.connect(path) as c:
        c.execute("""CREATE TABLE lsst_catalog_retry(oid TEXT NOT NULL, catalog TEXT NOT NULL,
                      via_antares INTEGER NOT NULL, due INTEGER NOT NULL, failures INTEGER NOT NULL,
                      PRIMARY KEY(oid, catalog))""")
        c.executemany("INSERT INTO lsst_catalog_retry VALUES(?,?,?,?,?)",
                      [("1", "VSX", 0, now+86400, 0), ("2", "VSX", 0, now+3600, 3),
                       ("3", "SIMBAD", 0, now+60, 2)])
    for _ in range(2):
        with closing(LSSTAlertStore(path)) as db:
            rows = db._exec_read(lambda c: c.execute(
                "SELECT due,archive_due,failures FROM lsst_catalog_retry ORDER BY oid").fetchall())
            assert now+300 <= rows[0][0] <= int(time.time())+300
            assert rows[0][1] == now+86400
            assert tuple(rows[1]) == (now+3600, now+3600, 3)
            assert tuple(rows[2]) == (now+60, 0, 2)


def test_stale_legacy_jobs_cannot_block_valid_targets(retry_store):
    from broker import lsst_bulk as bulk
    db = retry_store
    for oid in ("1", "2"):
        _queue_test_object(db, oid=oid, sources=("SIMBAD",))
    db._exec_write(lambda c: c.execute("UPDATE lsst_alerts SET enrich_json='{}' WHERE dia_object_id='1'"))
    db._exec_write(lambda c: c.execute("UPDATE lsst_catalog_retry SET due=1 WHERE oid='2'"))
    assert bulk._due(db, "SIMBAD", -1) == []
    assert bulk._due(db, "SIMBAD", 1) == []
    assert [j["oid"] for j in bulk._due(db, "SIMBAD", 1)] == ["2"]


def test_independent_fink_batch_overlaps_catalogs_and_reuses_clients(monkeypatch):
    import asyncio
    import threading
    from broker import lsst_enrichment as enrich

    ids = ["170019717277810782", "170019717277810783"]
    store = MagicMock()
    store.get_state.return_value = None
    store.list_alerts_needing_enrichment.return_value = [
        dict(dia_object_id=oid, ra_deg=150.0, dec_deg=2.0, latest_mjd=61389.5) for oid in ids]
    barrier = threading.Barrier(2, timeout=5)
    clients = []
    inputs = []

    def objects(oids):
        assert oids == ids
        barrier.wait()
        return {oid: {"oid": oid} for oid in ids}

    async def catalogs(coords):
        await asyncio.to_thread(barrier.wait)
        return [([], "")] * len(coords)

    def cutouts(oid, scorer, *, client, **kwargs):
        clients.append(client)
        assert not client.is_closed

    def refine(row, scorer, *, fink_diaobj, **kwargs):
        inputs.append((row["dia_object_id"], fink_diaobj["oid"]))
        return dict(best_stage="v9.1", score_update={}, catalog_meta={}, v32_refined=None,
                    v5_cutout_refined=None, v91_physics_refined=None)

    monkeypatch.setattr(enrich, "fetch_fink_objects_batch", objects)
    monkeypatch.setattr(enrich, "fetch_fink_cutouts_and_sources_sync", cutouts)
    monkeypatch.setattr(enrich, "apply_multimodal_refinement", refine)
    result = enrich_batch_sync(store, SimpleNamespace(v91_physics_fusion=True),
                               SimpleNamespace(crossmatch_batch=catalogs))
    assert sorted(inputs) == [(oid, oid) for oid in ids]
    assert len(clients) == 2 and clients[0] is clients[1] and clients[0].is_closed
    assert result["upgraded"] == 2 and not result["errors"]
