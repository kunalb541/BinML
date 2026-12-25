"""Offline asynchronous Gaia TAP lifecycle tests."""
import asyncio
import logging
from urllib.parse import parse_qs

import httpx
import pytest

from broker import gaia_async

URL = "https://gea.esac.esa.int/tap-server/tap/async"
JOB = URL + "/private_ID-123"
PHASE = JOB + "/phase"
RESULT = JOB + "/results/result"
START = ("POST", URL)
CHECK = ("GET", PHASE)
FETCH = ("GET", RESULT)
DELETE = ("DELETE", JOB)


@pytest.fixture(autouse=True)
def fast_polls(monkeypatch):
    monkeypatch.setattr(gaia_async, "_INITIAL_DELAY", 0.001)
    monkeypatch.setattr(gaia_async, "_POLL_INTERVAL", 0.001)


async def _request(responses, calls, coords=((12, 5),), timeout_s=1):
    async def handle(request):
        calls.append((request.method, str(request.url)))
        if request.method == "POST":
            form = parse_qs(request.content.decode())
            assert form["REQUEST"] == ["doQuery"] and form["PHASE"] == ["RUN"]
            assert form["FORMAT"] == ["json"] and form["MAXREC"] == ["101"]
            assert form["QUERY"][0].count("CONTAINS") == len(coords)
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return await response()
        return response

    # All job URLs must still be checked even with a redirect-following client.
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle), follow_redirects=True) as client:
        return await gaia_async.query_gaia_async(client, coords, timeout_s=timeout_s)


def _run(*responses, **kwargs):
    calls = []
    results = asyncio.run(_request(iter(responses), calls, **kwargs))
    assert JOB not in str(results)
    return calls, results


def _start(location=JOB):
    return httpx.Response(303, headers={"Location": location})


def _complete():
    return httpx.Response(200, text="COMPLETED\n")


def test_success_order_projection_and_redaction(caplog):
    caplog.set_level(logging.INFO, logger="httpx")
    source = [3835945178796313729, 12, 5] + [None]*12
    calls, rows = _run(
        _start(), httpx.Response(200, text="QUEUED"), httpx.Response(200, text="EXECUTING"),
        _complete(), httpx.Response(200, json={"data": [source]}), _start(URL),
        coords=[(100, 30)]*39 + [(12, 5)],
    )
    assert calls == [START, CHECK, CHECK, CHECK, FETCH, DELETE]
    assert len(rows) == 40 and all(r["provider"] == "ESA Gaia DR3" for r in rows)
    assert all(r["status"] == "ok" and not r["matched"] for r in rows[:-1])
    assert rows[-1]["matched"] and rows[-1]["raw"]["source_id"] == str(source[0])
    assert JOB not in caplog.text


@pytest.mark.parametrize("location", [
    "https://example.org/tap-server/tap/async/key", URL.replace("https:", "http:") + "/key",
    URL.replace("esa.int/", "esa.int@example.org/") + "/key", URL + "/../key", URL + "/%2Fkey",
    JOB + "/phase", JOB + "?x=1", JOB + "#x", URL + "/", URL, "/tap-server/tap/async/key", "",
])
def test_unverified_location_never_fetched_or_deleted(location):
    calls, rows = _run(_start(location))
    assert calls == [START]
    assert rows[0]["raw"]["reason"] == "invalid_response"


@pytest.mark.parametrize("reply,reason", [
    (httpx.Response(503), "overloaded"), (httpx.Response(429), "overloaded"),
    (httpx.Response(504), "timeout"), (httpx.ReadTimeout(JOB), "timeout"),
    (httpx.RemoteProtocolError(JOB), "unavailable"),
    (httpx.Response(200), "invalid_response"),
])
def test_no_resubmit_on_post_failure(reply, reason):
    calls, rows = _run(reply)
    assert calls == [START]
    assert rows[0]["status"] == "error" and rows[0]["raw"]["reason"] == reason


@pytest.mark.parametrize("phase,reason", [
    (httpx.Response(200, text="ERROR"), "unavailable"),
    (httpx.Response(200, text="ABORTED"), "unavailable"),
    (httpx.Response(200, text="nonsense"), "invalid_response"),
    (_start("https://example.org"), "invalid_response"),
    (httpx.Response(503), "overloaded"), (httpx.ReadTimeout(JOB), "timeout"),
])
def test_phase_failures_are_retryable_and_cleanup(phase, reason):
    calls, rows = _run(_start(), phase, _start(URL), coords=[(12, 5), (1, 2)])
    assert calls == [START, CHECK, DELETE]
    assert len(rows) == 2 and all(r["status"] == "error" and r["raw"]["reason"] == reason for r in rows)


@pytest.mark.parametrize("bad", [
    _start("https://example.org"), httpx.Response(206, json={"data": []}),
    httpx.Response(200, json={"data": [], "overflow": True}),
    httpx.Response(200, json={"data": [[5]]}), httpx.Response(200, text="invalid"),
])
def test_invalid_result_does_not_become_nonmatch(bad):
    calls, rows = _run(_start(), _complete(), bad, httpx.Response(200))
    assert calls == [START, CHECK, FETCH, DELETE]
    assert rows[0]["raw"]["reason"] == "invalid_response"


@pytest.mark.parametrize("where", ["phase", "result"])
def test_single_read_reconnect_and_cleanup_failure(where):
    failure = httpx.RemoteProtocolError("disconnect")
    reads = [_complete()]
    reads.insert(0 if where == "phase" else 1, failure)
    calls, rows = _run(_start(), *reads, httpx.Response(200, json={"data": []}), httpx.ConnectError(JOB))
    assert calls == [START, CHECK, CHECK if where == "phase" else FETCH, FETCH, DELETE]
    assert rows[0]["status"] == "ok"


def test_no_second_disconnect_retry():
    calls, rows = _run(_start(), httpx.RemoteProtocolError(JOB), _complete(), httpx.RemoteProtocolError(JOB),
                       httpx.Response(303))
    assert calls == [START, CHECK, CHECK, FETCH, DELETE]
    assert rows[0]["raw"]["reason"] == "unavailable"


async def _stall():
    await asyncio.Event().wait()


def test_total_budget_covers_hung_result_and_hung_cleanup():
    calls, rows = _run(_start(), _complete(), _stall, _stall, timeout_s=.1)
    assert calls == [START, CHECK, FETCH, DELETE]
    assert rows[0]["raw"]["reason"] == "timeout"


def test_cancel_preserves_cancellation_and_deletes_job():
    async def run():
        calls = []
        polling = asyncio.Event()

        async def wait():
            polling.set()
            await _stall()

        task = asyncio.create_task(_request(iter([_start(), wait, _start(URL)]), calls))
        await asyncio.wait_for(polling.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert calls == [START, CHECK, DELETE]

    asyncio.run(run())


@pytest.mark.parametrize("coords", [[], [(1, 2)]*41, [(1, -91)], [(99, float("nan"))]])
def test_invalid_batches_never_submitted(coords):
    with pytest.raises(ValueError):
        _run(coords=coords)
