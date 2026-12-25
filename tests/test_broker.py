"""Comprehensive tests for the BinML Roman Galactic Bulge Time-Domain Broker.

Covers:
  - 6-class alert triage & 2-update persistence policy
  - Spherical cone-search math & Galactic coordinate conversion (Sgr A* check)
  - Strictly causal 2-day replay (zero future lookahead) & incremental vs full parity
  - RAPID Kafka alert packet parser & baseline provenance priority
  - Catalog cross-match triage & caching (mocked TAP/VSX responses)
  - Full FastAPI REST API, Brahmaand JSON contract, CSV provenance exports, and live-mode guards
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

import binml
from broker.alerts import evaluate_alert
from broker.api import create_app
from broker.catalogs import summarize_xmatch
from broker.config import BrokerConfig
from broker.db import BrokerDB, angular_sep_deg, ra_dec_to_galactic
from broker.engine import BrokerEngine
from broker.ingest.rmdc26_replay import BulgeReplayIngestor
from broker.ingest.roman_live import normalize_roman_band, parse_rapid_alert_packet


# --------------------------------------------------------------------------- 1. Alerts & Persistence
def test_alert_persistence_and_all_six_classes():
    thresh = binml.GAPAWARE_THRESHOLD

    # 1st crossing above threshold -> ANOMALY_CANDIDATE (persistence = 1)
    p_anom = {"Flat": 0.01, "PSPL": 0.02, "NonPSPL": thresh + 0.01, "PeriodicVar": 0.0, "LongPeriodVar": 0.0, "Eruptive": 0.0}
    r1 = evaluate_alert(p_anom, anomaly_threshold=thresh, persistence_required=2)
    assert r1.alert_tier == "ANOMALY_CANDIDATE"
    assert r1.persistence_nonpspl == 1

    # 2nd consecutive crossing -> promoted to ANOMALY_CONFIRMED
    r2 = evaluate_alert(
        p_anom,
        prev_p_nonpspl=r1.p_nonpspl,
        prev_p_micro=r1.p_micro,
        prev_persistence_nonpspl=r1.persistence_nonpspl,
        prev_persistence_micro=r1.persistence_micro,
        anomaly_threshold=thresh,
        persistence_required=2,
    )
    assert r2.alert_tier == "ANOMALY_CONFIRMED"
    assert r2.persistence_nonpspl == 2
    assert "anomaly_confirmed" in r2.tags

    # Drop below threshold resets persistence counter
    p_flat = {"Flat": 0.95, "PSPL": 0.02, "NonPSPL": 0.01, "PeriodicVar": 0.01, "LongPeriodVar": 0.005, "Eruptive": 0.005}
    r3 = evaluate_alert(p_flat, prev_persistence_nonpspl=2, anomaly_threshold=thresh)
    assert r3.persistence_nonpspl == 0
    assert r3.alert_tier == "NONE"

    # Eruptive outburst is a first-class alert tier
    p_erupt = {"Flat": 0.02, "PSPL": 0.03, "NonPSPL": 0.02, "PeriodicVar": 0.01, "LongPeriodVar": 0.01, "Eruptive": 0.91}
    re = evaluate_alert(p_erupt)
    assert re.alert_tier == "ERUPTIVE_OUTBURST"
    assert "eruptive_outburst" in re.tags

    # Active periodic / long-period variable stars are first-class monitoring tiers
    p_per = {"Flat": 0.02, "PSPL": 0.01, "NonPSPL": 0.01, "PeriodicVar": 0.92, "LongPeriodVar": 0.03, "Eruptive": 0.01}
    rp = evaluate_alert(p_per)
    assert rp.alert_tier == "VARIABLE_ACTIVE"
    assert "periodic_variable" in rp.tags


# --------------------------------------------------------------------------- 2. Spherical Math & Coords
def test_spherical_separation_and_galactic_center():
    # At Dec = -29 deg, 1 deg in RA corresponds to cos(-29 deg) ~= 0.8746 deg on the sky
    sep = angular_sep_deg(267.0, -29.0, 268.0, -29.0)
    expected = math.degrees(2.0 * math.asin(math.cos(math.radians(-29.0)) * math.sin(math.radians(0.5))))
    assert abs(sep - expected) < 1e-6
    assert abs(sep - 0.8746) < 0.002

    # Sgr A* (RA 266.41683, Dec -29.00781) must map within ~0.1 deg of (l=0, b=0)
    l_deg, b_deg = ra_dec_to_galactic(266.41683, -29.00781)
    assert abs(l_deg) < 0.15
    assert abs(b_deg) < 0.15


# --------------------------------------------------------------------------- 3. Causal Replay & Parity
def test_replay_is_strictly_causal_and_incremental_matches_full_classifier(tmp_path):
    ing = BulgeReplayIngestor(source="synthetic", n_events=16, seed=12345)
    # Zero lookahead check: window [4.0, 6.0) must contain NO epochs < 4.0 or >= 6.0
    chunks = ing.fetch_window(4.0, 6.0)
    assert len(chunks) == 16
    for ch in chunks:
        for b, (mjd, mag, err) in ch.bands.items():
            rel = mjd - ch.t_start_mjd
            assert np.all(rel >= 4.0 - 1e-9)
            assert np.all(rel < 6.0 + 1e-9)

    cfg = BrokerConfig(
        db_path=str(tmp_path / "broker.db"),
        weights="gapaware",
        mode="replay",
        replay_source="synthetic",
        replay_n_events=16,
        replay_seed=12345,
        step_days=2.0,
    )
    engine = BrokerEngine(config=cfg, ingestor=ing)
    # Step in five 2-day chunks up to Day 10.0
    for _ in range(5):
        res = engine.step_replay(2.0)
        assert res["n_events_updated"] == 16

    assert engine.db.get_meta("current_day") == 10.0

    # Compare incremental DB probabilities at Day 10.0 against fresh direct Classifier.predict()
    # on the exact same MJD timestamps in [0, 10.0) — guarantees zero leakage & bit-exact binning!
    clf = engine.clf
    for ev_raw in ing._events[:5]:
        revealed = {}
        for b, (rel, mag, _err) in ev_raw.bands.items():
            sel = (rel >= 0.0) & (rel < 10.0)
            if np.any(sel):
                mjd_exact = ev_raw.t_start_mjd + rel[sel]
                revealed[b] = (mjd_exact - ev_raw.t_start_mjd, mag[sel])
        direct = clf.predict(revealed, m_base_ref=ev_raw.m_base_ref, t_start=0.0)
        stored = engine.db.get_event(ev_raw.oid)
        assert stored is not None
        assert stored["latest_label"] == direct.label
        assert abs(stored["p_nonpspl"] - direct.probabilities["NonPSPL"]) < 1e-5
        assert abs(stored["p_pspl"] - direct.probabilities["PSPL"]) < 1e-5
        assert abs(stored["p_eruptive"] - direct.probabilities["Eruptive"]) < 1e-5
    engine.db.close()


# --------------------------------------------------------------------------- 4. RAPID Kafka Parser
def test_rapid_kafka_packet_parser_and_baseline_priority():
    assert normalize_roman_band("W146") == "F146"
    assert normalize_roman_band("Z087") == "F087"
    assert normalize_roman_band("K213") == "F213"
    assert normalize_roman_band("UNKNOWN") is None

    packet = {
        "objectId": "RAPID_2027_0001",
        "candidate": {
            "ra": 267.5,
            "dec": -29.2,
            "mjd": 61452.5,
            "filter": "W146",
            "flux_uJy": 100.0,  # AB mag = 23.9 - 2.5*log10(100) = 18.9
            "ref_mag_f146": 20.1,
        },
        "prv_candidates": [
            {"mjd": 61450.0, "filter": "F146", "mag": 20.05, "mag_err": 0.01},
            {"mjd": 61451.0, "filter": "Z087", "mag": 21.30, "mag_err": 0.03},
        ],
    }
    ch_ref = parse_rapid_alert_packet(packet, season_start_mjd=61448.0)
    assert ch_ref is not None
    assert ch_ref.baseline_source == "rapid_ref_template"
    assert abs(ch_ref.m_base_ref - 20.1) < 1e-6
    assert "F146" in ch_ref.bands and "F087" in ch_ref.bands
    assert abs(ch_ref.bands["F146"][1][-1] - 18.9) < 1e-5

    # MSOS L4 Fiducial lookup takes precedence over RAPID template
    ch_fid = parse_rapid_alert_packet(packet, season_start_mjd=61448.0,
                                      baseline_lookup={"RAPID_2027_0001": 20.25})
    assert ch_fid is not None
    assert ch_fid.baseline_source == "msos_l4_fiducial"
    assert abs(ch_fid.m_base_ref - 20.25) < 1e-6


# --------------------------------------------------------------------------- 5. Catalog Triage Summary
def test_catalog_xmatch_summary_rules():
    assert summarize_xmatch([
        {"catalog": "SIMBAD", "matched": False, "status": "ok"},
        {"catalog": "VSX", "matched": True, "otype": "M", "period_days": 182.5, "status": "ok"},
        {"catalog": "GAIA_DR3", "matched": True, "mag_g": 16.4, "status": "ok"},
    ]) == "VSX:M (P=182.50d)"

    assert summarize_xmatch([
        {"catalog": "SIMBAD", "matched": True, "otype": "RR*", "sep_arcsec": 0.8, "status": "ok"},
        {"catalog": "VSX", "matched": False, "status": "ok"},
        {"catalog": "GAIA_DR3", "matched": False, "status": "ok"},
    ]) == "SIMBAD_VAR:RR*"

    assert summarize_xmatch([
        {"catalog": "SIMBAD", "matched": False, "status": "ok"},
        {"catalog": "VSX", "matched": False, "status": "ok"},
        {"catalog": "GAIA_DR3", "matched": False, "status": "ok"},
    ]) == "UNCATALOGUED"


# --------------------------------------------------------------------------- 6. FastAPI & Brahmaand Contract
def test_broker_api_and_brahmaand_contract(tmp_path):
    ing = BulgeReplayIngestor(source="synthetic", n_events=24, seed=20261210)
    cfg = BrokerConfig(
        db_path=str(tmp_path / "api_test.db"),
        weights="gapaware",
        mode="replay",
        replay_source="synthetic",
        replay_n_events=24,
        replay_seed=20261210,
    )
    engine = BrokerEngine(config=cfg, ingestor=ing)
    engine.reset_replay(bootstrap_days=20.0)
    app = create_app(engine)
    client = TestClient(app)

    # Dashboard HTML serves cleanly with Bramhaand branding, Powered by BinML, arXiv paper & GitHub docs
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "BRAMHAAND" in r_root.text
    assert "BinML" in r_root.text
    assert "https://arxiv.org/abs/2612.04300" in r_root.text
    assert "https://github.com/kunalb541/BinML" in r_root.text

    # Status & Provenance
    r_stat = client.get("/api/v1/status").json()
    assert r_stat["current_day"] == 20.0
    assert r_stat["counts"]["total"] == 24
    assert len(r_stat["provenance"]["weights_sha256"]) == 64
    assert r_stat["roman_timeline"]["gbtds_season1_start"] == "2027-02-12"

    # Alerts list: sim_truth hidden unless explicitly requested
    r_all = client.get("/api/v1/alerts?tier=ALL&limit=50").json()
    assert r_all["total"] == 24
    assert "sim_truth" not in r_all["alerts"][0]
    assert len(r_all["transients"]) == 24

    r_truth = client.get("/api/v1/alerts?tier=ALL&include_truth=true").json()
    assert "sim_truth" in r_truth["alerts"][0]

    # Spherical cone search around first star finds itself within 0.01 deg
    star0 = r_all["alerts"][0]
    oid0 = star0["oid"]
    r_cone = client.get(
        f"/api/v1/alerts?tier=ALL&ra={star0['ra_deg']}&dec={star0['dec_deg']}&radius=0.01"
    ).json()
    assert any(a["oid"] == oid0 for a in r_cone["alerts"])

    # Detail, lightcurve, probabilities (Brahmaand & full), snapshot, skymap, CSV exports
    r_det = client.get(f"/api/v1/alerts/{oid0}").json()
    assert r_det["event"]["oid"] == oid0
    assert len(r_det["evolution"]) == 10  # 20 days / 2 days = 10 updates
    assert "kunalb541.github.io/Brahmaand" in r_det["brahmaand_deep_link"]

    r_lc = client.get(f"/api/v1/alerts/{oid0}/lightcurve").json()
    assert len(r_lc["points"]) > 100
    assert {"mjd", "mag", "fid", "band"}.issubset(r_lc["points"][0].keys())

    r_prob_b = client.get(f"/api/v1/alerts/{oid0}/probabilities?format=brahmaand").json()
    assert isinstance(r_prob_b, list) and len(r_prob_b) == 6
    assert r_prob_b[0]["classifier"] == "lc_classifier"
    assert r_prob_b[0]["ranking"] == 1

    r_snap = client.get("/api/v1/snapshot/tonight-roman.json").json()
    assert r_snap["survey"] == "Roman-GBTDS"
    assert r_snap["count"] > 0

    r_sky = client.get("/api/v1/skymap").json()
    assert len(r_sky["stars"]) == 24

    r_csv = client.get(f"/api/v1/alerts/{oid0}/export.csv")
    assert r_csv.status_code == 200
    assert "sha256=" in r_csv.text
    assert "band,mjd,day_since_season_start,mag,mag_err" in r_csv.text

    r_bulk_csv = client.get("/api/v1/alerts.csv?tier=ALL")
    assert r_bulk_csv.status_code == 200
    assert oid0 in r_bulk_csv.text

    # Step +2 days advances season day cleanly
    r_step = client.post("/api/v1/replay/step").json()
    assert r_step["day_hi"] == 22.0

    # Live-mode guard: replay endpoints must return 403 when mode == "live"
    cfg_live = BrokerConfig(db_path=str(tmp_path / "live.db"), mode="live")
    eng_live = BrokerEngine(config=cfg_live, classifier=engine.clf)
    client_live = TestClient(create_app(eng_live))
    assert client_live.post("/api/v1/replay/step").status_code == 403
    assert client_live.post("/api/v1/replay/reset").status_code == 403

    # Partial cone-search parameters must return 422
    assert client.get("/api/v1/alerts?ra=267.5&dec=-29.0").status_code == 422

    engine.db.close()
    eng_live.db.close()


# --------------------------------------------------------------------------- 7. Audit Regression Tests
def test_audit_regressions_edge_cases(tmp_path):
    from broker.ingest.base import TelemetryChunk
    from broker.ingest.roman_live import MastS3ParquetIngestor

    # 1. MastS3ParquetIngestor rejects SQL-injection aws_region
    with pytest.raises(ValueError, match="aws_region"):
        MastS3ParquetIngestor("s3://b/lc.parquet", "s3://b/fid.parquet", aws_region="us-east-1'; DROP TABLE x;--")

    # 2. Early colour-only chunk (no F146) must not trigger SQLite FOREIGN KEY crash
    cfg = BrokerConfig(db_path=str(tmp_path / "edge.db"), mode="live")
    engine = BrokerEngine(config=cfg)
    colour_only = TelemetryChunk(
        oid="STAR_COL_ONLY", name="STAR_COL_ONLY", ra_deg=359.9, dec_deg=70.0, field="F1",
        m_base_ref=20.0, baseline_source="msos_l4_fiducial", t_start_mjd=61448.0,
        bands={"F087": (np.array([61449.0, 61449.25]), np.array([21.1, 21.2]), np.array([0.02, 0.02]))},
    )
    res_col = engine.ingest_chunks([colour_only], day_lo=0.0, day_hi=2.0)
    assert res_col["n_events_updated"] == 0
    assert engine.db.get_event("STAR_COL_ONLY") is None

    # 3. Empty window advances current_day cleanly (never loops forever)
    res_empty = engine.ingest_chunks([], day_lo=2.0, day_hi=4.0)
    assert res_empty["day_hi"] == 4.0
    assert engine.db.get_meta("current_day") == 4.0

    # 4. Duplicate OIDs in one batch merge cleanly; fallback baseline cannot downgrade Fiducial;
    #    and re-ingesting duplicate epochs does not re-increment persistence.
    t_a = 61448.0 + np.arange(0.1, 1.0, 0.02)
    t_b = 61448.0 + np.arange(1.0, 1.9, 0.02)
    ch1 = TelemetryChunk(
        oid="STAR_DUP", name="STAR_DUP", ra_deg=359.95, dec_deg=70.0, field="F1",
        m_base_ref=20.0, baseline_source="msos_l4_fiducial", t_start_mjd=61448.0,
        bands={"F146": (t_a, np.full_like(t_a, 20.0), np.full_like(t_a, 0.01))},
    )
    ch2 = TelemetryChunk(
        oid="STAR_DUP", name="STAR_DUP", ra_deg=359.95, dec_deg=70.0, field="F1",
        m_base_ref=21.5, baseline_source="rapid_packet_fallback", t_start_mjd=61448.0,
        bands={"F146": (t_b, np.full_like(t_b, 20.0), np.full_like(t_b, 0.01))},
    )
    res_dup = engine.ingest_chunks([ch1, ch2], day_lo=4.0, day_hi=6.0)
    assert res_dup["n_events_updated"] == 1
    ev = engine.db.get_event("STAR_DUP")
    assert ev["m_base_ref"] == 20.0
    assert ev["baseline_source"] == "msos_l4_fiducial"

    # Re-ingesting exact same photometry adds 0 new epochs & skips re-scoring
    res_re = engine.ingest_chunks([ch1], day_lo=6.0, day_hi=8.0)
    assert res_re["n_events_updated"] == 0

    # 5. High-Dec + RA 0/360 wrap-around cone search finds STAR_DUP at (ra=359.95, dec=70.0)
    hits, total = engine.db.query_alerts(tier="ALL", ra_deg=0.5, dec_deg=70.0, radius_deg=1.0)
    assert total == 1 and hits[0]["oid"] == "STAR_DUP"

    engine.db.close()


# --------------------------------------------------------------------------- 8. Event Simulator Lab
def test_event_simulator_all_ten_families_and_api(tmp_path):
    from broker.simulator import EVENT_PRESETS, simulate_event

    # Every template (10 GBTDS + 4 non-GBTDS HLTDS/HLWAS) generates clean finite 3-band curves
    for kind, spec in EVENT_PRESETS.items():
        ev = simulate_event(kind, seed=42)
        assert "F146" in ev.bands and "F087" in ev.bands and "F213" in ev.bands
        t146, m146, e146 = ev.bands["F146"]
        min_pts = 10 if "cadence_days" in spec["defaults"] else 5000
        assert t146.size >= min_pts and np.all(np.isfinite(m146)) and np.all(e146 > 0)

    # Transit produces real periodic dimmings (> m_base)
    tr = simulate_event("transit", params={"depth_mag": 0.05, "noise_mult": 0.1}, seed=7)
    assert np.max(tr.bands["F146"][1]) > tr.m_base_ref + 0.035

    ing = BulgeReplayIngestor(source="synthetic", n_events=12, seed=99)
    cfg = BrokerConfig(db_path=str(tmp_path / "sim.db"), mode="replay", replay_n_events=12)
    engine = BrokerEngine(config=cfg, ingestor=ing)
    engine.reset_replay(bootstrap_days=12.0)
    client = TestClient(create_app(engine))

    # Presets + stateless preview (transit + stellar_flare)
    r_pre = client.get("/api/v1/simulate/presets").json()
    assert "transit" in r_pre["presets"] and "stellar_flare" in r_pre["presets"]

    r_prev = client.post("/api/v1/simulate/preview", json={
        "event_type": "transit",
        "params": {"period": 2.5, "depth_mag": 0.04},
        "n_steps": 8,
    })
    assert r_prev.status_code == 200
    body = r_prev.json()
    assert body["final_label"] in binml.CLASS_NAMES
    assert len(body["evolution"]) == 8
    assert len(body["bands"]["F146"]) > 100

    # Inject custom simulated transit into live replay stream
    r_inj = client.post("/api/v1/simulate/inject", json={
        "event_type": "transit",
        "oid": "SIM-TRANSIT-01",
        "params": {"period": 3.1, "depth_mag": 0.035},
    })
    assert r_inj.status_code == 200
    assert r_inj.json()["oid"] == "SIM-TRANSIT-01"
    assert client.get("/api/v1/alerts/SIM-TRANSIT-01").status_code == 200

    # Live-mode guard: preview works statelessly, inject returns 403
    cfg_live = BrokerConfig(db_path=str(tmp_path / "sim_live.db"), mode="live")
    eng_live = BrokerEngine(config=cfg_live, classifier=engine.clf)
    client_live = TestClient(create_app(eng_live))
    assert client_live.post("/api/v1/simulate/preview", json={"event_type": "stellar_flare", "n_steps": 6}).status_code == 200
    assert client_live.post("/api/v1/simulate/inject", json={"event_type": "stellar_flare"}).status_code == 403

    engine.db.close()
    eng_live.db.close()


# --------------------------------------------------------------------------- 9. v1.5 OOD, Guardrails & Periodogram
def test_v15_ood_energy_faint_guard_and_time_gated_persistence():
    thresh = binml.GAPAWARE_THRESHOLD
    p_anom = {"Flat": 0.01, "PSPL": 0.01, "NonPSPL": thresh + 0.02, "PeriodicVar": 0.0, "LongPeriodVar": 0.0, "Eruptive": 0.0}

    # 1. Time-gated persistence: two updates only 0.02 days (29 min) apart must NOT double-confirm!
    r1 = evaluate_alert(
        p_anom, anomaly_threshold=thresh, persistence_required=2,
        current_mjd=61460.0, prev_persistence_mjd=None, min_persistence_gap_days=1.5,
    )
    assert r1.alert_tier == "ANOMALY_CANDIDATE"
    assert r1.persistence_nonpspl == 1

    r_fast = evaluate_alert(
        p_anom, prev_p_nonpspl=r1.p_nonpspl, prev_persistence_nonpspl=r1.persistence_nonpspl,
        prev_persistence_mjd=r1.persistence_mjd, current_mjd=61460.02,
        anomaly_threshold=thresh, persistence_required=2, min_persistence_gap_days=1.5,
    )
    assert r_fast.persistence_nonpspl == 1
    assert r_fast.alert_tier == "ANOMALY_CANDIDATE"

    r_ok = evaluate_alert(
        p_anom, prev_p_nonpspl=r_fast.p_nonpspl, prev_persistence_nonpspl=r_fast.persistence_nonpspl,
        prev_persistence_mjd=r_fast.persistence_mjd, current_mjd=61462.0,
        anomaly_threshold=thresh, persistence_required=2, min_persistence_gap_days=1.5,
    )
    assert r_ok.persistence_nonpspl == 2
    assert r_ok.alert_tier == "ANOMALY_CONFIRMED"

    # 2. High Logit Energy (e.g. M-dwarf flare E=-4.8 > -5.5) routes to OOD_NOVELTY instead of false ANOMALY!
    r_ood = evaluate_alert(
        p_anom, anomaly_threshold=thresh, energy_score=-4.8, ood_energy_threshold=-5.5,
        current_mjd=61460.0,
    )
    assert r_ood.ood_flag is True
    assert r_ood.alert_tier == "OOD_NOVELTY"
    assert "ood_novelty" in r_ood.tags

    # 3. Faint-source guardrail (m_base_ref > 24.5) caps tier at WATCH
    r_faint = evaluate_alert(
        p_anom, anomaly_threshold=thresh, m_base_ref=25.2, faint_mag_guard=24.5,
        current_mjd=61460.0,
    )
    assert r_faint.alert_tier == "WATCH"
    assert "faint_source_caution" in r_faint.tags


def test_generalized_lomb_scargle_periodogram_recovery():
    from broker.periodogram import generalized_lomb_scargle
    from broker.simulator import simulate_event

    # RR Lyrae injected at P = 0.583 days
    rr = simulate_event("rr_lyrae", params={"period": 0.583, "amp_mag": 0.65, "noise_mult": 0.3}, seed=11)
    t, m, e = rr.bands["F146"]
    res = generalized_lomb_scargle(t, m, e, p_min=0.1, p_max=5.0)
    assert res["best_period"] is not None
    assert abs(res["best_period"] - 0.583) / 0.583 < 0.015
    assert res["fap_1pct_power"] > 0.0 and res["fap_01pct_power"] >= res["fap_1pct_power"] and len(res["peaks"]) >= 1

    # Also test short-period eclipsing binary
    eb = simulate_event("eclipsing_binary", params={"period": 1.84, "primary_depth": 0.45, "noise_mult": 0.2}, seed=12)
    t2, m2, e2 = eb.bands["F146"]
    res2 = generalized_lomb_scargle(t2, m2, e2, p_min=0.2, p_max=10.0)
    assert res2["best_period"] is not None
    # May detect P or P/2 (equal eclipses harmonic)
    err_p = abs(res2["best_period"] - 1.84) / 1.84
    err_half = abs(res2["best_period"] - 0.92) / 0.92
    assert min(err_p, err_half) < 0.02


def test_lc_blobs_dip_and_spike_preservation_and_bin_state_fallback(tmp_path):
    from broker.db import pack_lc_blob, unpack_lc_blob_arrays

    # 5000 F146 points with ONE sharp transit dip (+0.08 mag) and ONE sharp caustic spike (-1.2 mag)
    rel = np.linspace(0.0, 72.0, 5000)
    mag = np.full_like(rel, 20.0)
    err = np.full_like(rel, 0.005)
    mag[1234] = 20.08  # narrow dip
    mag[3456] = 18.80  # narrow spike
    blob, n_pts = pack_lc_blob({"F146": (rel, mag, err)}, max_points_per_band=400)
    assert n_pts <= 460
    unpacked = unpack_lc_blob_arrays(blob)
    _, m_out, _ = unpacked["F146"]
    assert float(np.max(m_out)) >= 20.079  # dip preserved!
    assert float(np.min(m_out)) <= 18.801  # spike preserved!

    # Test bin_state reconstruction fallback when lc_blobs row is pruned/missing
    ing = BulgeReplayIngestor(source="synthetic", n_events=4, seed=7)
    cfg = BrokerConfig(db_path=str(tmp_path / "fallback.db"), mode="replay", replay_n_events=4)
    engine = BrokerEngine(config=cfg, ingestor=ing)
    engine.reset_replay(bootstrap_days=10.0)
    oid = engine.db.query_alerts(tier="ALL")[0][0]["oid"]
    with engine.db.transaction() as conn:
        conn.execute("DELETE FROM lc_blobs WHERE oid = ?", (oid,))
    reconstructed = engine.db.get_lightcurve(oid)
    assert "F146" in reconstructed and len(reconstructed["F146"]) > 20
    engine.db.close()


def test_public_metadata_and_docs_scripts(tmp_path):
    import re
    import broker

    engine = BrokerEngine(config=BrokerConfig(db_path=str(tmp_path / "docs.db"), mode="replay"))
    client = TestClient(create_app(engine))
    info = client.get("/openapi.json").json()["info"]
    assert info["version"] == broker.__version__
    assert "Bramhaand" in info["title"]
    for path in ("health", "ready", "status", "lsst/status"):
        assert client.get(f"/api/v1/{path}").json()["broker_version"] == broker.__version__
    dashboard = client.get("/")
    assert 'rel="canonical" href="https://www.bramhaand.com/"' in dashboard.text
    assert 'name="description"' in dashboard.text
    assert dashboard.text.count('type="application/atom+xml"') == 2
    assert "cdn.jsdelivr.net" not in dashboard.headers["Content-Security-Policy"]
    seen = set()
    for url in ("/docs", "/redoc", "/docs", "/redoc"):
        response = client.get(url)
        assert response.status_code == 200
        assert "./openapi.json" in response.text
        assert response.headers["Cache-Control"] == "no-store"
        policy = response.headers["Content-Security-Policy"]
        nonce = re.search(r"script-src 'nonce-([^']+)';", policy).group(1)
        assert nonce not in seen
        seen.add(nonce)
        scripts = re.findall(r"<script[^>]*>", response.text)
        assert scripts and all(f'nonce="{nonce}"' in script for script in scripts)
    engine.db.close()


def test_v15_api_ready_atom_periodogram_upload_vetting_and_admin_auth(tmp_path):
    import xml.etree.ElementTree as ET

    ing = BulgeReplayIngestor(source="synthetic", n_events=16, seed=20261210)
    cfg = BrokerConfig(
        db_path=str(tmp_path / "v15.db"),
        mode="replay",
        replay_n_events=16,
        admin_token="secret-roman-token-2027",
    )
    engine = BrokerEngine(config=cfg, ingestor=ing)
    engine.reset_replay(bootstrap_days=18.0)
    client = TestClient(create_app(engine))

    # 1. Readiness probe
    r_ready = client.get("/api/v1/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["db"]["db_ok"] is True

    # 2. Atom/RSS alert feed returns valid Atom XML
    r_atom = client.get("/api/v1/feeds/alerts.atom?tier=ALL")
    assert r_atom.status_code == 200
    assert "atom+xml" in r_atom.headers["content-type"]
    root = ET.fromstring(r_atom.content)
    assert root.tag.endswith("feed")
    assert len(root.findall("{http://www.w3.org/2005/Atom}entry")) == 16

    # 3. Periodogram endpoint on first star + custom POST periodogram
    oid = client.get("/api/v1/alerts?tier=ALL").json()["alerts"][0]["oid"]
    r_pg = client.get(f"/api/v1/alerts/{oid}/periodogram")
    assert r_pg.status_code == 200
    assert "periods" in r_pg.json() and "peaks" in r_pg.json()

    t_s = np.linspace(0.0, 20.0, 400)
    m_s = 19.5 + 0.25 * np.sin(2.0 * np.pi * t_s / 1.35)
    r_pg_post = client.post("/api/v1/simulate/periodogram", json={
        "time_days": t_s.tolist(), "mag": m_s.tolist(), "p_min": 0.2, "p_max": 5.0,
    })
    assert r_pg_post.status_code == 200
    assert abs(r_pg_post.json()["best_period"] - 1.35) < 0.03

    # 4. Stateless drag-and-drop CSV/ASCII light curve upload classifier
    lines = ["band,day,mag,mag_err"] + [f"F146,{t:.4f},{m:.4f},0.01" for t, m in zip(t_s, m_s)]
    r_up = client.post("/api/v1/classify/upload", json={
        "text": "\n".join(lines), "filename": "test_rr.csv", "n_steps": 6,
    })
    assert r_up.status_code == 200
    up_body = r_up.json()
    assert up_body["final_label"] in binml.CLASS_NAMES
    assert up_body["energy_score"] is not None
    assert len(up_body["evolution"]) == 6

    # 5. Admin Bearer token enforcement (401 missing, 403 invalid, 200 valid)
    assert client.post("/api/v1/replay/step").status_code == 401
    assert client.post("/api/v1/replay/step", headers={"Authorization": "Bearer wrong"}).status_code == 403
    auth = {"Authorization": "Bearer secret-roman-token-2027"}
    assert client.post("/api/v1/replay/step", headers=auth).status_code == 200

    # 6. Collaborator Vetting Log (POST requires admin token, GET/export open, filter works)
    assert client.post(f"/api/v1/alerts/{oid}/vetting", json={"disposition": "FOLLOW_UP"}).status_code == 401
    r_vet = client.post(
        f"/api/v1/alerts/{oid}/vetting",
        headers=auth,
        json={"reviewer": "kunal", "disposition": "FOLLOW_UP", "note": "Sharp caustic ingress"},
    )
    assert r_vet.status_code == 200
    assert r_vet.json()["saved"] is True

    r_vetted_list = client.get("/api/v1/alerts?tier=ALL&vetting=VETTED").json()
    assert r_vetted_list["total"] == 1 and r_vetted_list["alerts"][0]["oid"] == oid
    r_unvetted = client.get("/api/v1/alerts?tier=ALL&vetting=UNVETTED").json()
    assert r_unvetted["total"] == 15

    r_vcsv = client.get("/api/v1/vetting/export.csv")
    assert r_vcsv.status_code == 200
    assert "Sharp caustic ingress" in r_vcsv.text

    # 7. CSV formula injection neutralization, ?force=true xmatch admin gate, mag_err 422, CSP, 413 & 429
    r_inj_vet = client.post(
        f"/api/v1/alerts/{oid}/vetting",
        headers=auth,
        json={"reviewer": "=CMD()", "disposition": "ARTIFACT", "note": "+1+1 formula"},
    )
    assert r_inj_vet.status_code == 200
    r_vcsv2 = client.get("/api/v1/vetting/export.csv")
    assert "'=CMD()" in r_vcsv2.text and "'+1+1 formula" in r_vcsv2.text

    # ?force=true on /xmatch must require admin token even in replay mode
    assert client.post(f"/api/v1/alerts/{oid}/xmatch?force=true").status_code == 401

    # Mismatched mag_err length or inverted p_min >= p_max returns 422 (never 500)
    assert client.post(
        "/api/v1/simulate/periodogram",
        json={"time_days": [0.0, 1.0, 2.0], "mag": [20.0, 20.1, 20.2], "mag_err": [0.01]},
    ).status_code == 422
    assert client.post(
        "/api/v1/simulate/periodogram",
        json={"time_days": [0.0, 1.0], "mag": [20.0, 20.1], "p_min": 5.0, "p_max": 1.0},
    ).status_code == 422

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "frame-ancestors 'none'" in (r_html.headers.get("content-security-policy") or "")

    r_hdr = client.get("/api/v1/skymap")
    assert r_hdr.status_code == 200
    assert r_hdr.headers.get("x-content-type-options") == "nosniff"
    assert r_hdr.headers.get("x-frame-options") == "DENY"
    assert r_hdr.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert "max-age=" in (r_hdr.headers.get("cache-control") or "")

    r_big = client.post(
        "/api/v1/classify/upload",
        content=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": str(cfg.max_request_bytes + 1024)},
    )
    assert r_big.status_code == 413

    # Trigger per-IP rate limiter cleanly using a dedicated low-RPM config
    cfg_rl = BrokerConfig(db_path=str(tmp_path / "rl.db"), mode="replay", replay_n_events=4, rate_limit_rpm=6)
    eng_rl = BrokerEngine(config=cfg_rl, classifier=engine.clf)
    client_rl = TestClient(create_app(eng_rl))
    statuses = [
        client_rl.post(
            "/api/v1/simulate/periodogram",
            json={"time_days": [0.0, 1.0], "mag": [20.0, 20.1]},
            headers={"X-Real-IP": "203.0.113.42"},
        ).status_code
        for _ in range(8)
    ]
    assert 429 in statuses
    eng_rl.db.close()

    engine.db.close()

