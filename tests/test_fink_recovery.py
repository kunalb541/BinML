"""Offline checks for Fink /tags outage handling across worker restarts."""
from collections import deque
from datetime import datetime, timezone
from email.utils import formatdate
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from broker.ingest import fink_lsst as fink
from broker.lsst_db import LSSTAlertStore


@pytest.fixture
def api(monkeypatch, tmp_path):
    db = tmp_path / "alerts.db"
    ctx = SimpleNamespace(now=1800000000, calls=[], replies=deque(), store=LSSTAlertStore(db))

    def respond(request):
        assert request.url.path == "/api/v1/tags"
        ctx.calls.append(json.loads(request.content)["tag"])
        reply = ctx.replies.popleft()
        if isinstance(reply, Exception):
            raise reply
        return reply

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    monkeypatch.setattr(fink, "time", SimpleNamespace(time=lambda: ctx.now))
    monkeypatch.setattr(fink, "utc_now_iso", lambda: datetime.fromtimestamp(
        ctx.now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    ctx.poll = lambda **kw: fink.poll_live_fink_lsst(ctx.store, None, **kw)
    yield ctx
    ctx.store.close()


def test_outage_survives_restart_and_recovers_on_empty_arrays(api, caplog):
    tags = fink.DEFAULT_FINK_LSST_TAGS
    for attempt, delay in enumerate((60, 120, 240, 480, 900, 900), start=1):
        api.replies.append(httpx.Response(504, text="private gateway response"))
        result = api.poll()
        poll = result["tag_poll"]
        assert result["errors"] == 1 and result["by_tag"] == {}
        assert poll["state"] == "cooldown" and poll["reason"] == "gateway"
        assert poll["last_http_status"] == 504
        assert poll["attempted"] == poll["failed"] == 1
        assert poll["deferred"] == len(tags) - 1 and poll["succeeded"] == 0
        assert poll["consecutive_failures"] == attempt
        assert poll["retry_after_seconds"] == delay
        assert api.calls == list(tags[:attempt])
        assert "private" not in str(result) + caplog.text
        api.store.close()
        api.store = LSSTAlertStore(api.store.db_path)
        api.now += delay - 1
        skipped = api.poll()
        assert skipped["errors"] == skipped["tag_poll"]["attempted"] == 0
        assert skipped["tag_poll"]["deferred"] == len(tags)
        assert skipped["tag_poll"]["retry_after_seconds"] == 1
        assert skipped["polled_at"] == result["polled_at"] == api.store.get_state("last_fink_poll_utc")
        assert api.store.get_state("last_fink_poll_summary")["tag_poll"] == poll
        assert len(api.calls) == attempt
        api.now += 1
    assert caplog.text.count("Fink /tags unavailable") == len(tags)
    api.replies.extend(httpx.Response(200, json=[]) for _ in tags)
    result = api.poll()
    poll = result["tag_poll"]
    assert result["source"] == "fink_lsst" and result["scored"] == result["errors"] == 0
    assert result["by_tag"] == dict.fromkeys(tags, 0)
    assert poll["state"] == "ok" and poll["last_http_status"] == 200
    assert poll["attempted"] == poll["succeeded"] == poll["empty"] == len(tags)
    assert poll["consecutive_failures"] == poll["failed"] == poll["deferred"] == 0
    assert poll["retry_at_utc"] is None and poll["reason"] is None
    assert poll["last_success_utc"] == result["polled_at"]
    api.replies.append(httpx.Response(502))
    api.now += 5
    failure = api.poll()["tag_poll"]
    assert failure["last_success_utc"] == result["polled_at"]
    assert failure["retry_after_seconds"] == 60


@pytest.mark.parametrize("status,header,delay", [
    (429, "302", 302), (429, "bad", 60), (429, "9999999", 86400),
    (503, formatdate(1800000600, usegmt=True), 600),
])
def test_retry_after_blocks_remaining_tags_until_due(api, status, header, delay):
    api.replies.extend([httpx.Response(200, json=[]),
                        httpx.Response(status, headers={"Retry-After": header})])
    tags = ("one", "two", "three")
    poll = api.poll(tags=tags)["tag_poll"]
    assert poll["reason"] == ("rate_limited" if status == 429 else "gateway")
    assert poll["succeeded"] == poll["failed"] == poll["deferred"] == 1
    assert poll["retry_after_seconds"] == delay
    assert datetime.fromisoformat(poll["retry_at_utc"].replace("Z", "+00:00")).timestamp() == api.now + delay
    api.now += delay - 1
    assert api.poll(tags=tags)["tag_poll"]["state"] == "cooldown"
    assert api.calls == ["one", "two"]
    api.now += 1
    api.replies.extend(httpx.Response(200, json=[]) for _ in tags)
    assert api.poll(tags=tags)["tag_poll"]["state"] == "ok"
    assert api.calls[2:] == ["three", "one", "two"]


@pytest.mark.parametrize("reply,reason", [
    (httpx.ReadTimeout("read failed"), "timeout"),
    (httpx.ConnectError("offline"), "network"),
    (httpx.Response(200, json={"error": "down"}), "invalid_response"),
    (httpx.Response(200, json=[{"error": "down"}]), "invalid_response"),
    (httpx.Response(200, text="<html>"), "invalid_response"),
])
def test_broken_service_is_not_an_empty_result(api, reply, reason):
    api.replies.append(reply)
    poll = api.poll()["tag_poll"]
    assert poll["reason"] == reason and poll["state"] == "cooldown"
    assert poll["attempted"] == 1 and poll["empty"] == 0
    assert poll["last_success_utc"] is None


def test_tag_specific_and_object_errors_do_not_disable_other_tags(api, monkeypatch):
    api.replies.extend([httpx.Response(422), httpx.Response(200, json=[{"diaObjectId": 1}]),
                        httpx.Response(200, json=[])])
    monkeypatch.setattr(fink, "fetch_fink_object_lightcurve", Mock(side_effect=ValueError))
    result = api.poll(tags=("bad", "good", "empty"))
    assert result["by_tag"] == {"good": 0, "empty": 0} and result["errors"] == 2
    poll = result["tag_poll"]
    assert poll["state"] == "partial" and poll["succeeded"] == 2
    assert poll["object_errors"] == poll["failed"] == poll["empty"] == 1
    assert poll["retry_after_seconds"] == poll["deferred"] == 0


def test_rotate_when_scoring_budget_runs_out_and_deduplicate(api, monkeypatch):
    monkeypatch.setattr(api.store, "get_known_fink_objects", lambda: {"1"})
    upsert = Mock()
    monkeypatch.setattr(api.store, "upsert_alert", upsert)
    monkeypatch.setattr(fink, "fetch_fink_object_lightcurve", Mock(return_value=([], [], None)))
    monkeypatch.setattr(fink, "score_fink_object_payload", Mock(return_value={
        "score": {}, "live_meta": {}, "raw_photometry": {},
    }))
    for ids in ([1, 2, 2], [2, 3], [4, 5, 6]):
        api.replies.append(httpx.Response(200, json=[{"r:diaObjectId": oid} for oid in ids]))
    tags = ("one", "two", "three")
    first = api.poll(tags=tags, max_total=2)
    assert first["by_tag"] == {"one": 1, "two": 1} and first["tag_poll"]["deferred"] == 1
    assert api.poll(tags=tags, max_total=1)["by_tag"] == {"three": 1}
    assert api.calls == list(tags)
    assert [c.kwargs["dia_object_id"] for c in upsert.call_args_list] == ["2", "3", "4"]


def test_stopped_or_no_tags_does_not_report_a_fresh_poll(api):
    stop = threading.Event()
    stop.set()
    assert api.poll(stop_event=stop)["tag_poll"]["state"] == "stopped"
    assert api.poll(tags=())["tag_poll"]["attempted"] == 0
    assert api.calls == [] and api.store.get_state("last_fink_poll_utc") is None
