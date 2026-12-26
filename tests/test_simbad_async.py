"""Offline request and matching checks for persistent Harvard SIMBAD jobs."""
import asyncio
import logging
from urllib.parse import parse_qs

import httpx
import pytest

from broker.simbad_async import delete_simbad, poll_simbad, submit_simbad

BASE = "https://simbad.cfa.harvard.edu/simbad/sim-tap/async"
ALIAS = "http://simbad.harvard.edu/simbad/sim-tap/async"
ID = "secret_ID-39"
JOB = BASE + "/" + ID
CHECK = ("GET", JOB + "/phase")
RESULT = ("GET", JOB + "/results/result")
POINTS = [(0, 0), (0.001, 0), (90, 0)]


def _run(operation, *responses):
    calls = []
    replies = iter(responses)

    def handle(req):
        calls.append((req.method, str(req.url)))
        assert all(value == 6.0 for value in req.extensions["timeout"].values())
        if req.method == "POST":
            form = parse_qs(req.content.decode())
            assert form["REQUEST"] == ["doQuery"] and form["FORMAT"] == ["json"]
            assert form["PHASE"] == ["RUN"] and form["LANG"] == ["ADQL"]
            assert form["MAXREC"] == ["501"]
            assert form["QUERY"][0].startswith("SELECT TOP 501 main_id,otype,ra,dec FROM basic ")
            assert form["QUERY"][0].count("CONTAINS") == 80
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle), follow_redirects=True) as cli:
            return await operation(cli)

    return calls, asyncio.run(run())


def _redirect(to):
    return httpx.Response(303, headers={"Location": to})


def _phase(text="COMPLETED"):
    return httpx.Response(200, text=text)


def _submit(cli):
    return submit_simbad(cli, [(1, 2)]*80)


def _poll(cli):
    return poll_simbad(cli, ID, POINTS)


@pytest.mark.parametrize("base", [ALIAS, BASE, ALIAS.replace("http:", "https:")])
def test_fixed_location_and_no_automatic_follow(base):
    assert _run(_submit, _redirect(base + "/" + ID)) == ([("POST", BASE)], ID)


@pytest.mark.parametrize("location", [
    ALIAS + "/../evil", ALIAS + "/foo%2Fbar", ALIAS + "/id#bad", ALIAS + "/id?x=1",
    BASE + "/job/results/result", BASE + "/a:b", BASE + "/", BASE + "/hello world",
    BASE.replace("edu", "edu.evil.org") + "/id", BASE.replace("edu", "edu@evil.org") + "/id",
    "https://example.org/simbad/sim-tap/async/id", "/simbad/sim-tap/async/id",
])
def test_reject_unsafe_locations(location):
    assert _run(_submit, _redirect(location)) == ([("POST", BASE)], None)


@pytest.mark.parametrize("response", [httpx.Response(200), httpx.Response(503), httpx.ReadTimeout(ID)])
def test_failed_submission_not_repeated(response):
    assert _run(_submit, response) == ([("POST", BASE)], None)


@pytest.mark.parametrize("job_id", ["", None, "a/b", "../b", "x?y", "%2e%2e", JOB, "é", "x"*256])
def test_no_poll_or_cleanup_for_unsafe_persisted_id(job_id):
    assert _run(lambda c: poll_simbad(c, job_id, POINTS)) == ([], ("failed", []))
    assert _run(lambda c: delete_simbad(c, job_id)) == ([], None)


@pytest.mark.parametrize("coords", [[], [(0, 0)]*81, [(0, -95)], [("x", 0)], [(float("nan"), 0)]])
def test_invalid_targets_are_not_sent(coords):
    assert _run(lambda c: submit_simbad(c, coords)) == ([], None)
    assert _run(lambda c: poll_simbad(c, ID, coords)) == ([], ("failed", []))


@pytest.mark.parametrize("reply,expected", [
    (_phase("EXECUTING\n"), "pending"), (_phase("PENDING"), "pending"),
    (_phase("QUEUED"), "pending"), (httpx.Response(503), "pending"),
    (httpx.ReadTimeout(ID), "pending"), (httpx.Response(404), "failed"),
    (_redirect("https://example.org"), "failed"), (_phase("ABORTED"), "failed"),
    (_phase("ERROR"), "failed"), (_phase(""), "failed"),
])
def test_nonterminal_job_or_failed_phase(reply, expected):
    assert _run(_poll, reply) == ([CHECK], (expected, []))


def test_nearest_match_uses_actual_distance_and_cleans_up(caplog):
    caplog.set_level(logging.INFO, logger="httpx")
    payload = {"metadata": [{"name": n} for n in ("main_id", "otype", "ra", "dec")],
               "data": [[" far ", "Star", .001, 0], [" near ", " RR* ", 359.9999, 0]]}
    calls, (status, matches) = _run(_poll, _phase(), httpx.Response(200, json=payload))
    assert calls == [CHECK, RESULT] and status == "completed"
    assert len(matches) == 3
    assert all(r["catalog"] == "SIMBAD" and r["provider"] == "SIMBAD Harvard" and
               r["status"] == "ok" for r in matches)
    assert matches[0]["match_name"] == "near" and matches[0]["otype"] == "RR*"
    assert matches[0]["sep_arcsec"] == .36 and matches[0]["raw"]["n_within_radius"] == 2
    assert matches[1]["match_name"] == "far" and matches[1]["sep_arcsec"] == 0
    assert not matches[2]["matched"] and matches[2]["raw"]["count"] == 0
    assert _run(lambda c: delete_simbad(c, ID), _redirect(ALIAS)) == ([("DELETE", JOB)], None)
    assert ID not in str(matches) and ID not in caplog.text


def test_validated_empty_result_is_a_nonmatch():
    _, (status, rows) = _run(_poll, _phase(), httpx.Response(200, json={"data": []}))
    assert status == "completed" and len(rows) == len(POINTS)
    assert all(not row["matched"] for row in rows)


@pytest.mark.parametrize("payload", [
    {}, {"data": None}, {"data": [], "overflow": True}, {"data": [], "QUERY_STATUS": "OVERFLOW"},
    {"data": [], "truncated": True}, {"data": [], "OVERFLOW": True}, {"data": [], "Error": "quota"},
    {"data": [], "error": "failed"}, {"data": [], "metadata": []},
    {"data": [["name", "type", 0, 0]]*501}, {"data": [["", "type", 0, 0]]},
    {"data": [["a", "type", 0, 0], ["a", "type", 0, 0]]},
    {"data": [["a", "type", 0]]}, {"data": [["a", "type", 55, 1]]},
    {"data": [["a", "type", "nan", 1]]},
])
def test_incomplete_or_malformed_reply_is_never_a_negative_match(payload):
    assert _run(_poll, _phase(), httpx.Response(200, json=payload)) == ([CHECK, RESULT], ("failed", []))


@pytest.mark.parametrize("reply,expected", [
    (httpx.Response(200, content=b""), "failed"), (httpx.Response(206, json={"data": []}), "failed"),
    (httpx.Response(200, headers={"Content-Range": "bytes 0-10/200"}, json={"data": []}), "failed"),
    (_redirect("https://example.org"), "failed"), (httpx.ConnectError(ID), "pending"),
    (httpx.Response(429), "pending"),
])
def test_invalid_or_unavailable_results(reply, expected):
    assert _run(_poll, _phase(), reply) == ([CHECK, RESULT], (expected, []))


@pytest.mark.parametrize("response", [
    httpx.Response(200, json={"data": []}),
    httpx.Response(200, json={"metadata": [{"name": "wrong"}], "data": []}),
    httpx.Response(200, json={"metadata": [{"name": n} for n in ("main_id", "otype", "ra", "dec")],
                              "data": [], "QUERY_STATUS": "OVERFLOW"}),
    httpx.Response(206, json={"data": []}),
    httpx.Response(200, headers={"Content-Range": "bytes 0-5/100"}, json={"data": []}),
    httpx.Response(200, content=b" " * 1048576 + b'{"data":[]}'),
    httpx.Response(302, headers={"Location": "https://example.org/"}),
    httpx.ReadTimeout("slow response"),
])
def test_sync_bad_or_incomplete_results_are_retryable(response):
    from broker.simbad_async import query_simbad_sync
    from broker.catalogs import capture_failure

    calls = []

    def respond(req):
        calls.append(req.url.host)
        if isinstance(response, Exception):
            raise response
        return response

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), follow_redirects=True) as cli:
            with capture_failure() as issue:
                assert await query_simbad_sync(cli, POINTS) == []
                assert issue.get("reason")
            assert await query_simbad_sync(cli, [(0, 1)] * 27) == []
            assert await query_simbad_sync(cli, [(0, 91)]) == []
            assert await query_simbad_sync(cli, POINTS, mirror="https://invalid.test/") == []
            assert await query_simbad_sync(cli, POINTS, mirror=[]) == []
    asyncio.run(run())
    assert calls == ["simbad.cfa.harvard.edu"]
