"""The counts are the same with and without their indexes, and each of them uses its own index."""
from contextlib import closing
import hashlib
import json
import random
import sqlite3

import pytest

from broker import lsst_db
from broker.lsst_db import LSSTAlertStore

INDEXES = lsst_db._COUNT_INDEXES
BASE = json.dumps({**dict.fromkeys(lsst_db._BASE_FIELDS, 0), "top_class": "SNIa"})
# The wording before the indexes came. The shared conditions must select the same rows.
OLD_WORDING = {
    lsst_db._TNS_NAMED: "tns_name IS NOT NULL AND tns_name != ''",
    lsst_db._PENDING: """lc_blob IS NOT NULL AND top_class_sky <> 'Flat' AND ra_deg IS NOT NULL AND dec_deg IS NOT NULL
        AND (COALESCE(model_stage, 'v2.1') = 'v2.1' OR base_score_json IS NOT NULL)
        AND (model_stage IS NULL OR model_stage NOT LIKE 'v9%' OR enriched_mjd IS NULL OR latest_mjd > enriched_mjd)""",
}
OLD_PROGRESS = f"""SELECT COUNT(*),
    COUNT(CASE WHEN model_stage = 'v9.1' AND enriched_mjd IS NOT NULL
          AND (latest_mjd IS NULL OR latest_mjd <= enriched_mjd) THEN 1 END),
    COUNT(CASE WHEN model_stage LIKE 'v9%' AND enriched_mjd IS NOT NULL
          AND (latest_mjd IS NULL OR latest_mjd <= enriched_mjd) THEN 1 END),
    COUNT(CASE WHEN {OLD_WORDING[lsst_db._PENDING]} THEN 1 END)
    FROM lsst_alerts WHERE lc_blob IS NOT NULL"""


def _fill(store, n=1500):
    """Mix all columns that the counts read, with missing and empty values and equal times."""
    rng = random.Random(1)

    def write(con):
        for i in range(n):
            label = rng.choice(["Flat", "SNIa", "AGN", "RR Lyrae", "Other"])
            row = dict(
                dia_object_id=str(1000 + i * 7919 % 100003), ra_deg=rng.choice([None, 1., 2.]), dec_deg=rng.choice([None, 1., 2.]),
                latest_mjd=rng.choice([None, 61000., 61001., 61002.]), enriched_mjd=rng.choice([None, 61000., 61001., 61002.]),
                n_valid_obs=rng.choice([0, 1, 3, 4, 9]), tns_name=rng.choice([None, "", " ", "AT 2026a"]),
                tns_type=rng.choice([None, "", "SN Ia", "AGN"]), top_class_sky=label, top_class_pl=rng.choice([label, "Flat", "SNIa"]),
                fink_tag=rng.choice([None, "", "antares:x", "ANTARES:y", "in_tns", "fink:z"]),
                top_prob_sky=.5, top_prob_pl=.5, probs_sky_json="{}", probs_pl_json="{}", superclass_sky_json="{}",
                conformal_set_sky_json='["SNIa"]', conformal_set_pl_json="[]", is_class99_anomaly=rng.randint(0, 1),
                model_stage=rng.choice(["v2.1", "v9.1", "v9.1-base", "V9.1", "v5", ""]), base_score_json=rng.choice([None, BASE]),
                source_broker=rng.choice(["", "fink", "antares", "other"]), lc_blob=rng.choice([None, b"x", b"x", b""]), updated_at="")
            con.execute(f"INSERT INTO lsst_alerts({','.join(row)}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))
        # The indexes must follow later changes too.
        con.execute("UPDATE lsst_alerts SET model_stage='v9.1', enriched_mjd=latest_mjd WHERE rowid % 7 = 0")
        con.execute("UPDATE lsst_alerts SET latest_mjd=61003, n_valid_obs=5, source_broker='fink' WHERE rowid % 11 = 0")
        con.execute("DELETE FROM lsst_alerts WHERE rowid % 13 = 0")
    store._exec_write(write)


def _drop(store):
    store._exec_write(lambda con: [con.execute(f"DROP INDEX {name}") for name in INDEXES])


def _present(store):
    return INDEXES.keys() & {row[0] for row in store._exec_read(
        lambda con: con.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall())}


def _counts(store):
    return [json.dumps(store._summary_stats()), store.prospective_tns_summary(), store.pending_enrichment_count(),
            store.count_alerts(), sorted(store.get_known_fink_objects()),
            *([row["dia_object_id"] for row in store.list_alerts_needing_enrichment(limit, stage)]
              for limit in (3, 20, 500) for stage in ("v9", "v5"))]


def _lists(store):
    return [[row["dia_object_id"] for row in store.list_alerts(sort=sort, limit=500, dashboard=dashboard, **which)]
            for sort in ("latest_mjd", "n_obs", "n_alerts", "top_prob", "ood", "jsd") for dashboard in (True, False)
            for which in ({}, dict(tns_only=True), dict(ood_only=True), dict(prior_flip=True), dict(top_class="SNIa"))]


class _Recorder:
    """A connection that also keeps how SQLite runs each statement on the alert table, with its real parameters."""

    def __init__(self, con):
        self.con, self.plans = con, {}

    def execute(self, sql, params=()):
        if "lsst_alerts" in sql:
            steps = self.con.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
            self.plans[" ".join(sql.split())] = " | ".join(step[3] for step in steps)
        return self.con.execute(sql, params)


def _plans(store, monkeypatch):
    seen = _Recorder(store._ro())
    monkeypatch.setattr(store, "_ro", lambda: seen)
    _counts(store)
    # Only the v9 stage has an index. The older ones pass their stage as a parameter.
    return {sql: steps for sql, steps in seen.plans.items() if "NOT LIKE ?" not in sql}


@pytest.fixture
def store():
    with closing(LSSTAlertStore(":memory:")) as db:
        _fill(db)
        yield db


def test_answers_do_not_depend_on_the_indexes(store):
    assert _present(store) == INDEXES.keys()
    counts, lists = _counts(store), _lists(store)
    summary = json.loads(counts[0])
    assert all(summary["enrichment"].values()) and summary["tns_crossmatched"] and summary["dashboard_counts"]["sky"]["flat_count"]
    assert counts[1]["n_classified_tns"] and counts[2] and all(counts[4:])
    assert store._exec_read(lambda con: con.execute("PRAGMA integrity_check").fetchone()[0]) == "ok"
    _drop(store)
    assert not _present(store)
    assert _counts(store) == counts
    # The order of objects that tie in a sort stays as well.
    assert _lists(store) == lists


def test_new_wording_selects_the_same_rows(store):
    def rows(where):
        return store._exec_read(lambda con: [r[0] for r in con.execute(f"SELECT rowid FROM lsst_alerts WHERE {where} ORDER BY rowid")])
    for now, before in OLD_WORDING.items():
        assert rows(now) == rows(before) != []
    total, current, attempted, pending = store._exec_read(lambda con: con.execute(OLD_PROGRESS).fetchone())
    assert store._summary_stats()["enrichment"] == dict(
        with_photometry=total, v91_current=current, fallback=attempted - current,
        waiting_for_data=total - attempted - pending, pending=pending)


@pytest.mark.parametrize("index, part", [
    ("idx_lsst_active", "GROUP BY 1, 2"),
    ("idx_lsst_source", "GROUP BY source_broker"),
    ("idx_lsst_tns_named", "COUNT(*) FROM lsst_alerts WHERE COALESCE(tns_name"),
    ("idx_lsst_tns_typed", "tns_type != '' ORDER BY latest_mjd DESC"),
    ("idx_lsst_pending", "SELECT count(*)"),
    ("idx_lsst_pending", "ORDER BY latest_mjd DESC LIMIT"),
    ("idx_lsst_pending", "ORDER BY latest_mjd ASC LIMIT"),
    ("idx_lsst_pending", "COUNT(CASE WHEN model_stage"),
    ("idx_lsst_refined", "COUNT(CASE WHEN model_stage"),
    ("idx_lsst_no_curve", "COUNT(CASE WHEN model_stage"),
    ("idx_lsst_from_fink", "SELECT dia_object_id FROM lsst_alerts WHERE source_broker"),
])
def test_each_count_uses_its_index(store, monkeypatch, index, part):
    plans = [steps for sql, steps in _plans(store, monkeypatch).items() if part in sql]
    assert plans and all(f"INDEX {index}" in steps for steps in plans)


def test_no_count_reads_the_whole_table(store, monkeypatch):
    plans = _plans(store, monkeypatch)
    assert len(plans) >= 12
    assert [sql for sql, steps in plans.items()
            if any(step.startswith("SCAN") and "INDEX" not in step for step in steps.split(" | "))] == []


def test_opening_again_changes_nothing(tmp_path):
    path = tmp_path / "again.db"
    LSSTAlertStore(path).close()

    def version():
        with closing(sqlite3.connect(path)) as con:
            return con.execute("PRAGMA schema_version").fetchone()[0], con.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall()
    first = version()
    LSSTAlertStore(path).close()
    assert version() == first


def test_an_older_database_gets_the_indexes(tmp_path):
    path = tmp_path / "older.db"
    with closing(LSSTAlertStore(path)) as store:
        _fill(store)
        _drop(store)
        counts = _counts(store)
    with closing(LSSTAlertStore(path)) as store:
        assert _present(store) == INDEXES.keys()
        assert _counts(store) == counts


def test_a_database_from_before_the_refinement_columns_gets_the_indexes(tmp_path):
    added = ("model_stage", "enriched_mjd", "enrich_json", "base_score_json", "source_broker")
    with closing(LSSTAlertStore(":memory:")) as store:
        sql = store._mem_con.execute("SELECT sql FROM sqlite_master WHERE name='lsst_alerts'").fetchone()[0]
    with closing(sqlite3.connect(tmp_path / "first.db")) as con:
        con.execute("\n".join(line for line in sql.splitlines() if not line.strip().startswith(added)))
    with closing(LSSTAlertStore(tmp_path / "first.db")) as store:
        assert _present(store) == INDEXES.keys()


def test_a_changed_index_needs_a_new_name():
    """A database keeps the definition it already has for a name. The query would then read the whole table again."""
    assert {name: hashlib.sha256(" ".join(spec.split()).encode()).hexdigest()[:8] for name, spec in INDEXES.items()} == {
        "idx_lsst_active": "86e0205f",
        "idx_lsst_source": "5ebab25b",
        "idx_lsst_tns_named": "8e2dd601",
        "idx_lsst_tns_typed": "40c3cfaa",
        "idx_lsst_pending": "bf77a686",
        "idx_lsst_from_fink": "dc1dcd36",
        "idx_lsst_refined": "b0fcacd1",
        "idx_lsst_no_curve": "a5d6c457",
    }
