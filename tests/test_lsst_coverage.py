"""Offline checks for consumed historical rows and bounded audit retention."""
import json
from unittest.mock import MagicMock

import httpx
import pytest

from broker import lsst_coverage as coverage
from broker.ingest import antares_lsst as ant
from broker.lsst_db import LSSTAlertStore


CURSOR = {"mjd_lo": 61200, "mjd_hi": 61201, "offset": 70}


def _poll(monkeypatch, payload, *, audit=True, limit=3):
    def get_page(request):
        assert int(request.url.params["offset"]) == CURSOR["offset"]
        return httpx.Response(200, json=payload)

    def tokenize(loc, *_args, **_kwargs):
        lid = loc["locus_id"]
        if lid == "ANTbad":
            raise ValueError("internal test failure")
        return dict(n_valid=int(lid != "ANTempty"), live_meta={"dia_object_id": lid}, raw_photometry={})

    store = MagicMock()
    store.get_known_antares_loci.return_value = {"ANTknown": 61200.5}
    store.get_state.return_value = None
    client = httpx.Client(transport=httpx.MockTransport(get_page))
    with monkeypatch.context() as patch:
        patch.setattr(ant.httpx, "Client", lambda **_: client)
        patch.setattr(ant, "fetch_antares_locus_alerts_and_cats", lambda *_a, **_k: ([], []))
        patch.setattr(ant, "tokenize_antares_v2_lsst_locus", tokenize)
        result = ant.poll_live_antares_lsst(
            store, MagicMock(), tags=("rubin_all",), audit_backfill=audit, max_total=limit,
            mjd_lo=CURSOR["mjd_lo"], mjd_hi=CURSOR["mjd_hi"], start_offset=CURSOR["offset"],
        )
    assert store.upsert_alert.call_count == result["scored"]
    return result


def _row(lid):
    return dict(locus_id=lid, properties=dict(newest_alert_id="lsst:123", newest_alert_observation_time=61200.5))


def test_mid_page_audit_reconciles_outcomes_and_hides_ids(tmp_path, monkeypatch):
    rows = [None, {"locus_id": "ANTother"}, _row("ANTknown"), _row("ANTgood"),
            _row("ANTgood"), _row("ANTbad"), _row("ANTempty"), _row("ANTnext")]
    page = _poll(monkeypatch, {"data": rows, "meta": {"count": 78}})
    assert page["next_offset"] == 77 and not page["reached_end"]
    assert page["scored"] == 1 and page["errors"] == 2
    assert page["audit"] == dict(scanned=7, duplicates=2, filtered=2, failed=2, fetch_errors=0,
                                 failed_locus_ids=["ANTbad", "ANTempty"])
    path = tmp_path / "broker.db"
    store = LSSTAlertStore(path)
    try:
        latest = coverage.record_backfill_page(store, CURSOR, page)
        assert latest["start_offset"] == 70 and latest["next_offset"] == 77
        assert latest["mjd_hi"] == 61201 and latest["mjd_lo"] == 61200
    finally:
        store.close()

    reopened = LSSTAlertStore(path)
    try:
        summary = coverage.backfill_summary(reopened)
        assert summary["latest"] == latest and summary["retained_failed_ids"] == 2
        assert "ANTbad" not in json.dumps(summary)
        assert reopened.get_state(coverage.LEDGER_KEY)[0]["failed_locus_ids"] == ["ANTbad", "ANTempty"]
        # Existing live/admin polling responses must not include IDs.
        assert "audit" not in _poll(monkeypatch, {"data": rows}, audit=False)
    finally:
        reopened.close()


@pytest.mark.parametrize("payload", [
    {"data": [], "meta": {"count": 100}},
    {"data": None},
    {"error": "temporarily unavailable"},
    {"data": [], "errors": [{"status": 503}]},
])
def test_invalid_page_cannot_close_window(monkeypatch, payload):
    page = _poll(monkeypatch, payload)
    assert not page["reached_end"] and page["next_offset"] == CURSOR["offset"]
    assert not page["by_tag"] and page["errors"] == page["audit"]["fetch_errors"] == 1
    assert page["audit"]["scanned"] == page["audit"]["failed"] == 0


def test_short_page_with_more_hits_does_not_close_window(monkeypatch):
    page = _poll(monkeypatch, {"data": [_row("ANTok")], "meta": {"count": 85}})
    assert not page["reached_end"] and page["next_offset"] == 71
    assert page["scored"] == page["audit"]["scanned"] == 1


def test_window_retention_and_valid_end(monkeypatch):
    store = LSSTAlertStore(":memory:")
    try:
        assert coverage.backfill_summary(store)["latest"] is None
        monkeypatch.setattr(coverage, "PAGE_LIMIT", 2)
        fail = _poll(monkeypatch, {"data": [_row("ANTbad")]})
        ok = _poll(monkeypatch, {"data": [_row("ANTok")]})
        empty = _poll(monkeypatch, {"data": [], "meta": {"count": 70}})
        assert empty["reached_end"] and empty["errors"] == 0
        for page in (fail, ok, empty):
            coverage.record_backfill_page(store, CURSOR, page)
        summary = coverage.backfill_summary(store)
        assert summary["pages"] == 2
        assert summary["retained_failed_ids"] == summary["totals"]["failed"] == 0
        assert summary["totals"]["scored"] == 1 and summary["latest"]["reached_end"]
    finally:
        store.close()
