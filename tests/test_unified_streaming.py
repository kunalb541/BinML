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

    ids = [str(1000 + i) for i in range(55)]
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
            return ([{"catalog": "GAIA_DR3", "matched": False}, {"catalog": "TNS", "matched": True, "match_name": "SN 2026abc", "otype": "SN Ia"}], "Matched TNS")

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
    assert out["upgraded"] == 1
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
