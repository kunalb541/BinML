"""Public API fixtures only. Running the suite never contacts a broker."""
import asyncio
from collections import Counter
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

_path = Path(__file__).resolve().parents[1] / "scripts" / "check_rubin_coverage.py"
_spec = importlib.util.spec_from_file_location("check_rubin_coverage", _path)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


A, B, C, D = (str(170028500597080185 + i) for i in range(4))


def locus(*ids):
    return {"locus": {"properties": {"survey": {"lsst": {
        "dia_object_id": list(ids), "ss_object_id": [] if ids else ["12345"],
    }}}}}


def page(*loci, total=None):
    return {"data": list(loci), "meta": {"count": len(loci) if total is None else total}}


def response(data):
    return httpx.Response(200, content=json.dumps(data).encode())


def run(overrides=None, limit=3):
    calls = Counter()
    ids = {}
    overrides = overrides or {}

    def handler(request):
        url = str(request.url).split("?")[0]
        if url == check.ANTARES:
            query = json.loads(request.url.params["elasticsearch_query"])["query"]
            assert request.method == "GET"
            assert int(request.url.params["limit"]) == 2 * limit
            assert request.url.params["offset"] == "0"
            if "terms" in query:
                key = "terms"
                ids[key] = query["terms"][check.OBJECT_FIELD]
                default = page(locus(A), locus(B))
            else:
                key = "slice"
                interval = query["bool"]["must"][1]["range"][check.TIME_FIELD]
                assert interval == {"gte": 61399.2, "lt": 61399.4}
                default = page(locus(), locus(C), locus(D), total=5739)
        elif url.startswith(check.FINK + "/"):
            key = url.rsplit("/", 1)[-1]
            body = json.loads(request.content)
            assert request.method == "POST" and body["output-format"] == "json"
            if key == "tags":
                assert body["tag"] == "in_tns" and body["n"] == limit
                default = [{"r:diaObjectId": int(x)} for x in (A, B, A)]
            else:
                assert key == "objects"
                ids[key] = body["diaObjectId"].split(",")
                default = [{"r:diaObjectId": int(x)} for x in reversed(ids[key])]
        elif url == check.BROKER + "/status":
            key = "status"
            default = {"alerts": {"backfill_audit": {"latest": {"mjd_lo": 61399.2, "mjd_hi": 61399.4}}}}
        else:
            assert url.startswith(check.BROKER + "/alerts/") and request.method == "GET"
            key = url.rsplit("/", 1)[-1]
            default = {"dia_object_id": key}
        calls[key] += 1
        value = overrides.get(key, default)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, httpx.Response) else response(value)

    async def probe():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await check.probe(client, limit=limit)

    result = asyncio.run(probe())
    assert sum(calls.values()) <= 5 + 2 * limit
    assert all(n == 1 for n in calls.values())
    return result, calls, ids


def test_independent_seeds_exact_ids_and_solar_exclusion():
    result, calls, ids = run()
    assert ids == {"terms": [A, B], "objects": [C, D]}
    assert result["fink_to_antares"] == {"found": [A, B], "missing": [], "unknown": []}
    assert result["antares_to_fink"]["found"] == [C, D]
    assert result["solar_only_excluded"] == 1
    assert result["production"]["found"] == [A, B, C, D]
    assert sum(calls.values()) == 9


def test_complete_empty_results_and_specific_404_count_as_missing():
    result, _, _ = run({
        "terms": page(), "objects": [{"r:diaObjectId": D}],
        A: httpx.Response(404, json={"detail": f"LSST diaObjectId {A!r} not found"}),
        B: httpx.Response(404, json={"detail": "Not Found"}),
        C: None, D: {"dia_object_id": A},
    })
    assert result["fink_to_antares"]["missing"] == [A, B]
    assert result["antares_to_fink"]["missing"] == [C]
    assert result["production"] == {"found": [], "missing": [A], "unknown": [B, C, D]}


def test_ambiguous_and_duplicate_loci_are_unknown():
    result, calls, _ = run({
        "terms": page(locus(A), locus(A), locus(B, D)), "slice": page(locus(C, D)),
    })
    assert result["fink_to_antares"]["unknown"] == [A, B]
    assert result["antares_to_fink"]["unknown"] == [C, D]
    assert calls["objects"] == calls[C] == calls[D] == 0


@pytest.mark.parametrize("bad", [
    page(locus(A), total=2), page(locus(C)), page(locus()), page(locus(float(A))),
    {"meta": {"count": 0}, "errors": ["failed"], "data": []}, {"data": []},
    httpx.Response(200, content=b""), httpx.Response(206, json=page()), httpx.ReadTimeout("timeout"),
])
def test_incomplete_reverse_lookup_never_yields_missing(bad):
    result, _, _ = run({"terms": bad})
    assert result["fink_to_antares"]["unknown"] == [A, B]
    assert result["fink_to_antares"]["missing"] == []
    assert result["antares_to_fink"]["found"] == [C, D]


@pytest.mark.parametrize("bad", [
    None, {"error": "no service"}, [{"diaObjectId": float(D)}],
    [{"diaObjectId": A}], [{"diaObjectId": C}]*2, httpx.ConnectError("offline"),
])
def test_fink_objects_unknown_on_bad_response(bad):
    result, _, _ = run({"objects": bad})
    assert result["antares_to_fink"]["unknown"] == [C, D]
    assert result["antares_to_fink"]["missing"] == []
    assert result["fink_to_antares"]["found"] == [A, B]


def test_provider_backoff_and_independent_local_lookups():
    result, calls, _ = run({"tags": httpx.Response(429)})
    assert result["fink_to_antares"]["error"] == "HTTP 429"
    assert not calls["objects"] and not calls["terms"]
    assert result["antares_to_fink"]["unknown"] == [C, D]
    assert result["production"]["found"] == [C, D]


def test_no_retry_or_false_missing_on_production_outage():
    result, calls, _ = run({A: httpx.Response(503)})
    assert result["production"]["unknown"] == [A, B, C, D]
    assert not calls[B] and not calls[C] and not calls[D]


def test_invalid_status_does_not_trigger_unbounded_scan():
    result, calls, _ = run({"status": {}})
    assert result["antares_to_fink"]["error"]
    assert not calls["slice"] and not calls["objects"]


def test_empty_seed_does_not_claim_success():
    result, calls, _ = run({"tags": [], "slice": page(locus())})
    assert result["antares_to_fink"]["error"] and result["fink_to_antares"]["error"]
    assert not calls["terms"] and not calls["objects"]


@pytest.mark.parametrize("limit", [0, 11, True])
def test_invalid_limits_do_not_make_requests(limit):
    with pytest.raises(ValueError):
        run(limit=limit)

def test_too_large_response_is_unknown(monkeypatch):
    monkeypatch.setattr(check, "MAX_BYTES", 1024)
    result, _, _ = run({"objects": httpx.Response(200, content=b" "*1025 + b"[]")})
    assert result["antares_to_fink"]["unknown"] == [C, D]
    assert result["antares_to_fink"]["error"] == "response too large"


def test_empty_complete_fink_response_and_overlapping_seeds():
    result, calls, _ = run({"slice": page(locus(A), locus(D)), "objects": []})
    assert result["antares_to_fink"]["missing"] == [A, D]
    assert result["production"]["found"] == [A, B, D]
    assert calls[A] == 1
