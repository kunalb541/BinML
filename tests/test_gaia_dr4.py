"""Offline DR4 completeness and bounded-job lifecycle checks."""
import asyncio
import logging
from urllib.parse import parse_qs

import httpx
import pytest

from broker import gaia_dr4 as dr4

URL = "https://gea.esac.esa.int/tap-server/tap/async"
JOB = URL + "/private_128"
SID = 6322099988766554321


def payload(*rows):
    return {"metadata": [{"name": name} for name in dr4.COLUMNS], "data": list(rows)}


def source(oid=SID, ra=12.0):
    return [oid, ra, 5.0, 1.0, .1, None, None, None, None, 18.0, 1.0, None, None, 1.0, 300, None, None]


def test_empty_cone_and_shared_source_are_distinct():
    result = dr4._nearest(payload(source(SID + 2, 12.0002), source(), source(SID + 1)),
                           [(12, 5), (12.00001, 5), (60, 5)])
    assert result[2] is None
    assert result[0]["source_id"] == result[1]["source_id"] == str(SID)
    assert result[0]["sep"] < result[1]["sep"] < .1
    assert result[1]["pmra"] is None


@pytest.mark.parametrize("body", [
    {}, {"data": []}, dict(payload(), data={}), dict(payload(), status="OVERFLOW"),
    dict(payload(), overflow=True), dict(payload(), error="failed"),
    dict(payload(), QUERY_STATUS="ERROR"), payload(source(), source()),
    payload(source(float(SID))), payload(source(0)), payload(source(SID, 50)),
    payload(source(SID, 400)), payload(source()[:-1]), payload([*source()[:-2], "NaN", None]), payload([*source()[:-1], 7]),
    payload(*[source(SID + i) for i in range(dr4.LIMIT + 1)]),
])
def test_incomplete_replies_cannot_create_nonmatches(body):
    with pytest.raises(ValueError):
        dr4._nearest(body, [(12, 5)])


def test_the_listed_variable_type_is_text():
    assert dr4._nearest(payload([*source()[:-1], "DSCT|SXPHE"]), [(12, 5)])[0]["phot_variable_best_class"] == "DSCT|SXPHE"
    assert dr4._nearest(payload(source()), [(12, 5)])[0]["phot_variable_best_class"] is None


@pytest.mark.parametrize("coords", [[], [(10, 0)] * 101, [(True, 12)], [(0, -91)], [(float("nan"), 0)]])
def test_invalid_targets(coords):
    with pytest.raises(ValueError):
        dr4.GaiaLookup(coords)


def test_private_job_resumes_without_reposting_and_rate_limits_requests(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="httpx")
    calls, delays = [], []

    async def pause(delay):
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", pause)

    def handle(request):
        calls.append((request.method, str(request.url)))
        if request.method == "POST":
            form = parse_qs(request.content.decode())
            assert "gaiadr4.gaia_source" in form["QUERY"][0]
            assert form["QUERY"][0].count("CONTAINS") == 2
            assert form["MAXREC"] == ["501"]
            return httpx.Response(303, headers={"Location": JOB})
        if request.method == "DELETE":
            raise httpx.ReadTimeout("cleanup failed")
        if request.url.path.endswith("/phase"):
            return httpx.Response(200, text="EXECUTING" if len(calls) == 2 else "COMPLETED")
        return httpx.Response(200, json=payload(source()))

    async def check():
        job = dr4.GaiaLookup([(12, 5), (30, 5)])
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            assert await job.advance(client) is None
            assert len(calls) == 1
            assert await job.advance(client) is None
            assert len(calls) == 2
            near = await job.advance(client)
            assert near[0]["source_id"] == str(SID)
            assert near[1] is None
            await job.close(client)

    asyncio.run(check())
    assert calls == [("POST", URL), ("GET", JOB + "/phase"), ("GET", JOB + "/phase"),
                     ("GET", JOB + "/results/result"), ("DELETE", JOB)]
    assert len(delays) == 4 and all(.5 < delay <= 1 for delay in delays)
    assert "private_128" not in caplog.text


@pytest.mark.parametrize("location", ["https://example.invalid/job", JOB + "?query", JOB + "/../x", JOB + "#page"])
def test_off_archive_job_is_never_followed_or_deleted(location):
    calls = []

    def handle(request):
        calls.append(str(request.url))
        return httpx.Response(303, headers={"Location": location})

    async def check():
        job = dr4.GaiaLookup([(12, 5)])
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle), follow_redirects=True) as client:
            with pytest.raises(dr4.Unavailable):
                await job.advance(client)
            await job.close(client)

    asyncio.run(check())
    assert calls == [URL]


@pytest.mark.parametrize("index,value", [(4, 0.0), (6, -1.0), (11, 1.01), (12, -.1)])
def test_bad_uncertainties_and_probabilities_are_not_treated_as_matches(index, value):
    row = source()
    row[index] = value
    with pytest.raises(ValueError):
        dr4._nearest(payload(row), [(12, 5)])


def test_oversized_body_cannot_be_a_successful_archive_job(monkeypatch):
    monkeypatch.setattr(dr4, "MAX_REPLY_BYTES", 10)

    async def check():
        def handle(request):
            return httpx.Response(303, headers={"Location": JOB}, content=b"x" * 11)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            with pytest.raises(dr4.Unavailable):
                await dr4.GaiaLookup([(12, 5)]).advance(client)

    asyncio.run(check())
