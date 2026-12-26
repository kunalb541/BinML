"""Stage B must consume a raw score for exactly the accepted history."""
from contextlib import closing

import pytest

from broker.lsst_db import LSSTAlertStore


@pytest.fixture
def store():
    with closing(LSSTAlertStore(":memory:")) as db:
        yield db


def score(label, n, p):
    other = "Active" if label == "Flat" else "AGN"
    return dict(
        n_valid_obs=n, top_class=label, top_prob=p, top_class_plasticc=label,
        top_prob_plasticc=p / 2, probabilities={label: p, other: 1 - p},
        probabilities_plasticc={label: p / 2, other: 1 - p / 2},
        superclass_probabilities={"test": p},
        conformal_set_95=[label, other], conformal_set_size=2,
        conformal_set_95_plasticc=[other], mahalanobis_norm_score=2 * p,
        is_ood_95=p > .7, is_ood_99=p > .8, epistemic_jsd=p / 4,
        is_class99_anomaly_candidate=p > .75,
    )


def ingest(db, epoch=61000, n=2, label="RRL", *, visits=None, stage="v2.1", p=.62):
    raw = score(label, n, p)
    meta = dict(ra=150., dec=-2., latest_mjd=epoch, first_mjd=60999.,
                n_dia_sources=n if visits is None else visits)
    db.upsert_alert("1", raw, meta, {"mjd": [60999., epoch], "band": ["r", "i"]},
                    model_stage=stage)
    return raw


def refine(db, epoch=61000, expected=None):
    return db.update_enrichment(
        "1", score=score("Dwarf-Nova", 2, .86), model_stage="v9.1",
        enriched_mjd=epoch, expected_alert=expected, enrich_payload={"matches": []},
    )


def check_pending(db, n):
    rows = db.list_alerts_needing_enrichment()
    assert db.summary_stats()["enrichment"]["pending"] == db.pending_enrichment_count() == len(rows) == n
    return rows


def test_original_score_survives_promotions_and_restart_without_public_leak(tmp_path):
    path = tmp_path / "alerts.db"
    with closing(LSSTAlertStore(path)) as db:
        original = ingest(db)
        assert refine(db)
        assert refine(db)
    with closing(LSSTAlertStore(path)) as db:
        row = db.get_alert("1")
        assert row["top_class"] == "Dwarf-Nova"
        assert row == db.list_alerts()[0]
        assert "base_score_json" not in row
        assert "base_score_json" not in db.get_enrich_payload("1")
        base = db.get_base_alert(row)
        assert base["model_stage"] == "v2.1"
        assert {k: base[k] for k in original} == original
        check_pending(db, 0)


@pytest.mark.parametrize("epoch", [61000.00001, 61001.0])
def test_active_epoch_keeps_published_result_but_queues_only_new_raw_input(store, epoch):
    ingest(store)
    assert refine(store)
    old = store.get_alert("1")
    raw = ingest(store, epoch, 3, "EB", p=.73)
    assert store.get_base_alert(old) is None
    assert not refine(store, expected=old)
    public = store.get_alert("1")
    assert public["top_class"] == "Dwarf-Nova" and public["enriched_mjd"] == 61000
    assert store.summary_stats()["enrichment"]["v91_current"] == 0
    base, = check_pending(store, 1)
    assert base == store.get_base_alert(public)
    assert base["model_stage"] == "v2.1"
    assert {k: base[k] for k in raw} == raw
    assert refine(store, epoch, base)
    check_pending(store, 0)


def test_older_or_equal_coverage_cannot_replace_fused_score_or_input(store):
    original = ingest(store)
    assert refine(store)
    curve = store.get_lightcurve("1")
    ingest(store, 60999., 8, "Flat")
    ingest(store, 61000., 2, "Flat")
    public = store.get_alert("1")
    assert public["top_class"] == "Dwarf-Nova" and public["n_valid_obs"] == 2
    assert store.get_lightcurve("1") == curve
    assert store.get_base_alert(public)["probabilities"] == original["probabilities"]
    check_pending(store, 0)


@pytest.mark.parametrize("epoch", [61000., 61001.])
def test_flat_replaces_old_class_and_clears_enrichment(store, epoch):
    ingest(store)
    assert refine(store)
    ingest(store, epoch, 3, "Flat")
    public = store.get_alert("1")
    assert public["model_stage"] == "v2.1" and public["top_class"] == "Flat"
    assert public["enriched_mjd"] is None and store.get_enrich_payload("1") is None
    assert store.get_base_alert(public) == public
    check_pending(store, 0)
    assert store.summary_stats()["enrichment"]["waiting_for_data"] == 1


@pytest.mark.parametrize("n,visits", [(3, 3), (384, 500)])
def test_equal_time_richer_history_invalidates_cached_result(store, n, visits):
    ingest(store, n=n if n == 384 else 2)
    assert refine(store)
    prior = store.get_alert("1")
    raw = ingest(store, n=n, label="EB", visits=visits)
    assert store.get_enrich_payload("1") is None
    assert not refine(store, expected=prior)
    base, = check_pending(store, 1)
    assert base["probabilities"] == raw["probabilities"]
    assert base["enriched_mjd"] is None


def test_legacy_fused_row_needs_new_data_before_reuse(store):
    ingest(store, stage="v9.1")
    # A previously queued, stale row has no recoverable raw probability vector.
    store._exec_write(lambda con: con.execute("UPDATE lsst_alerts SET enriched_mjd=60999"))
    assert store.get_base_alert(store.get_alert("1")) is None
    check_pending(store, 0)
    assert store.summary_stats()["enrichment"]["waiting_for_data"] == 1
    ingest(store, epoch=61001., n=3, label="EB")
    assert check_pending(store, 1)[0]["top_class"] == "EB"


def test_legacy_raw_score_is_saved_on_first_promotion(store):
    raw = ingest(store)
    store._exec_write(lambda con: con.execute("UPDATE lsst_alerts SET base_score_json=NULL"))
    base, = check_pending(store, 1)
    assert refine(store, expected=base)
    recovered = store.get_base_alert(store.get_alert("1"))
    assert {k: recovered[k] for k in raw} == raw


@pytest.mark.parametrize("epoch", [60999., 61000.])
def test_rejected_packets_cannot_move_source_or_replace_catalog_metadata(store, epoch):
    ingest(store)
    assert refine(store)
    original = store.get_alert("1")
    store.upsert_alert("1", score("RRL", 2, .62),
                       dict(ra=20., dec=25., latest_mjd=epoch, first_mjd=60999.,
                            n_dia_sources=2, simbad_otype="QSO"),
                       {"mjd": [60999., epoch], "band": ["g", "z"]})
    assert store.get_alert("1") == original


def test_same_epoch_raw_replacement_invalidates_inflight_refinement(store):
    ingest(store)
    first, = check_pending(store, 1)
    ingest(store, label="EB")
    next_row, = check_pending(store, 1)
    assert first["updated_at"] != next_row["updated_at"]
    assert store.get_base_alert(first) is None
    assert not refine(store, expected=first)
    assert refine(store, expected=next_row)
    assert store.get_base_alert(store.get_alert("1"))["top_class"] == "EB"


def test_shorter_antares_context_can_only_fill_missing_fields_on_the_same_source(store):
    base = ingest(store, n=120)
    assert refine(store)
    meta = dict(ra=150., dec=-2., latest_mjd=61000., n_dia_sources=4,
                hostgal_photoz=.19, hostgal_photoz_err=.03, fink_main_label="ANTARES:ANTexample",
                simbad_otype="QSO", tns_name="SN unrelated")
    curve = store.get_lightcurve("1")
    before = store.get_alert("1")

    def send(**kwargs):
        store.upsert_alert("1", score("AGN", 4, .98), dict(meta, **kwargs),
                           {"mjd": [1., 2., 3., 4.]}, fink_tag="antares:test")

    send(ra=130.)
    send(latest_mjd=60999.)
    assert store.get_alert("1") == before
    send()
    after = store.get_alert("1")
    assert after == dict(before, fink_main_label="ANTARES:ANTexample", updated_at=after["updated_at"],
                         hostgal_photoz=.19, hostgal_photoz_err=.03)
    send(fink_main_label="ANTARES:ANTdifferent", hostgal_photoz=.38)
    send(hostgal_photoz=.38, hostgal_photoz_err=.13)
    assert store.get_alert("1") == after
    assert store.get_lightcurve("1") == curve
    assert store.get_base_alert(after)["probabilities"] == base["probabilities"]


@pytest.mark.parametrize("through_enrichment", [True, False])
def test_new_tns_designation_drops_the_old_type(store, through_enrichment):
    ingest(store, n=8, label="SNIa")

    def update(name, typ):
        meta = {"tns_name": name, "tns_type": typ}
        sc = score("SNIa", 8, .82)
        if through_enrichment:
            assert store.update_enrichment("1", score=sc, model_stage="v9.1",
                                           enriched_mjd=61000, catalog_meta=meta)
        else:
            store.upsert_alert("1", sc, dict(meta, latest_mjd=61000, n_dia_sources=8),
                               store.get_lightcurve("1"))
        row = store.get_alert("1")
        return row["tns_name"], row["tns_type"]

    assert update("SN 2025abc", "SN Ia") == ("SN 2025abc", "SN Ia")
    assert update("AT2025abc", None) == ("AT2025abc", "SN Ia")
    assert update("", "SN II") == ("AT2025abc", "SN Ia")
    assert store.prospective_tns_summary()["named_agreement"]["overall"]["top_match"] == 1
    assert update("AT 2026xyz", None) == ("AT 2026xyz", None)
    assert store.prospective_tns_summary()["named_agreement"]["typed_rows"] == 0
    assert update("SN 2026xyz", "SN II") == ("SN 2026xyz", "SN II")
