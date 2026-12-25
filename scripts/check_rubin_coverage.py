"""On-demand, read-only Rubin object checks. Run with --json to retain exact IDs.

The two source populations differ. These counts describe only the sampled IDs.
A missing ID means absent from a successful query at the time of this probe.
No retries, scoring, ingestion, credentials, or writes to the broker.
Exit 0 when all sampled objects are present, 1 on misses, or 2 if inconclusive.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone

import httpx

BROKER = "https://www.bramhaand.com/api/v1/lsst"
FINK = "https://api.lsst.fink-portal.org/api/v1"
ANTARES = "https://api.antares.noirlab.edu/v2/loci"
OBJECT_FIELD = "properties.survey.lsst.dia_object_id"
TIME_FIELD = "properties.newest_alert_observation_time"
MAX_SAMPLE = 10
MAX_BYTES = 2 * 1024 * 1024


class Unknown(Exception):
    """Insufficient evidence to record a negative result."""


def _oid(value):
    # Fink returns JSON integers, ANTARES and the broker return strings.
    text = str(value)
    if not (text.isascii() and text.isdecimal() and 1 <= len(text) <= 19
            and not text.startswith("0") and int(text) < 2**63):
        raise Unknown("invalid Rubin ID")
    return text


def _fink_ids(rows, limit):
    if not isinstance(rows, list) or len(rows) > limit:
        raise Unknown("invalid Fink page")
    return list(dict.fromkeys(_oid(row.get("r:diaObjectId", row.get("diaObjectId"))) for row in rows))


def _loci(payload, limit, *, requested=None):
    rows = payload["data"]
    total = payload["meta"]["count"]
    if (payload.get("error") or payload.get("errors") or not isinstance(rows, list)
            or type(total) is not int or total < len(rows) or len(rows) > limit
            or (total and not rows)):
        raise Unknown("invalid ANTARES page")
    if requested is not None and total != len(rows):
        raise Unknown("truncated ANTARES lookup")
    # A single locus can contain multiple Rubin objects. Neither an angular
    # coincidence nor newest_alert_id (a source ID) identifies the object.
    seen, ambiguous = set(), set()
    solar = 0
    for item in rows:
        lsst = item.get("locus", item)["properties"]["survey"]["lsst"]
        values = lsst.get("dia_object_id")
        if not isinstance(values, list):
            raise Unknown("invalid ANTARES IDs")
        ids = {_oid(value) for value in values}
        if requested is not None and ids.isdisjoint(requested):
            raise Unknown("unrelated ANTARES result")
        if not ids:
            if not lsst.get("ss_object_id"):
                raise Unknown("unexpected ANTARES locus")
            solar += 1
            continue
        if len(ids) > 1:
            ambiguous.update(ids)
        ambiguous.update(seen & ids)
        seen.update(ids)
    return seen - ambiguous, ambiguous, solar


class _PublicAPI:
    """Small serial request budget with a shared deadline and host backoff."""

    def __init__(self, client):
        self.client = client
        self.deadline = asyncio.get_running_loop().time() + 35
        self.paused = set()

    async def get(self, url, *, query=None, limit=None, body=None, oid=None):
        host = httpx.URL(url).host
        if host in self.paused:
            raise Unknown("provider paused")
        remaining = self.deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise Unknown("time budget exhausted")

        async def read():
            kwargs = {}
            if query is not None:
                kwargs["params"] = {"elasticsearch_query": json.dumps({"query": query}),
                                    "limit": limit, "offset": 0}
            if body is not None:
                kwargs["json"] = {**body, "output-format": "json"}
            async with self.client.stream("POST" if body else "GET", url, follow_redirects=False, **kwargs) as r:
                if r.status_code == 429 or r.status_code >= 500:
                    self.paused.add(host)
                if r.status_code != 200 and not (oid and r.status_code == 404):
                    raise Unknown(f"HTTP {r.status_code}")
                content = bytearray()
                async for chunk in r.aiter_bytes():
                    if len(content) + len(chunk) > MAX_BYTES:
                        raise Unknown("response too large")
                    content.extend(chunk)
                payload = json.loads(content)
                if r.status_code == 404:
                    if payload.get("detail") == f"LSST diaObjectId {oid!r} not found":
                        return None
                    raise Unknown("unverified HTTP 404")
                if payload is None:
                    raise Unknown("empty response")
                return payload

        try:
            return await asyncio.wait_for(read(), min(5, remaining))
        except (asyncio.TimeoutError, httpx.HTTPError) as exc:
            raise Unknown(type(exc).__name__) from exc
        except (ValueError, AttributeError, RecursionError) as exc:
            raise Unknown("invalid JSON") from exc


def _summary(ids, found=(), unknown=(), error=None):
    ids, found, unknown = set(ids), set(found), set(unknown)
    if error is not None:
        unknown = ids - found
    result = dict(found=sorted(found), missing=sorted(ids - found - unknown), unknown=sorted(unknown))
    if error is not None:
        result["error"] = str(error) if isinstance(error, Unknown) else "invalid response"
    return result


_BAD = (Unknown, KeyError, TypeError, AttributeError, ValueError, OverflowError)


async def probe(client, limit=3, tag="in_tns"):
    """At most 5 + 2*limit requests. The independent seeds never use the other's hits."""
    if type(limit) is not int or not 1 <= limit <= MAX_SAMPLE:
        raise ValueError("limit out of range")
    api = _PublicAPI(client)
    report = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tag": tag, "limit": limit}
    fink, antares, ambiguous = [], [], set()
    try:
        fink = _fink_ids(await api.get(FINK + "/tags", body={"tag": tag, "n": limit}), limit)
        if not fink:
            raise Unknown("empty Fink tag sample")
        terms = {"terms": {OBJECT_FIELD: fink}}
        page = await api.get(ANTARES, query=terms, limit=2 * limit)
        found, mixed, _ = _loci(page, 2 * limit, requested=fink)
        report["fink_to_antares"] = _summary(fink, found, mixed.intersection(fink))
    except _BAD as exc:
        report["fink_to_antares"] = _summary(fink, error=exc)

    try:
        latest = (await api.get(BROKER + "/status"))["alerts"]["backfill_audit"]["latest"]
        lo, hi = float(latest["mjd_lo"]), float(latest["mjd_hi"])
        if not 40000 <= lo < hi <= 90000 or hi - lo > 1:
            raise Unknown("invalid production MJD slice")
        report["antares_mjd"] = [lo, hi]
        window = {"bool": {"must": [{"exists": {"field": "properties.survey.lsst"}},
                                    {"range": {TIME_FIELD: {"gte": lo, "lt": hi}}}]}}
        page = await api.get(ANTARES, query=window, limit=2 * limit)
        eligible, mixed, solar = _loci(page, 2 * limit)
        report["solar_only_excluded"] = solar
        # Simplify repeats by keeping the selection deterministic within this page.
        sample = sorted(eligible | mixed)[:limit]
        ambiguous = mixed.intersection(sample)
        antares = sorted(eligible.intersection(sample))
        if not sample:
            raise Unknown("empty ANTARES sample")
        found = []
        if antares:
            rows = await api.get(FINK + "/objects", body={"diaObjectId": ",".join(antares)})
            found = _fink_ids(rows, len(antares))
            if len(found) != len(rows) or set(found).difference(antares):
                raise Unknown("unexpected Fink object results")
        report["antares_to_fink"] = _summary(sample, found, ambiguous)
    except _BAD as exc:
        report["antares_to_fink"] = _summary(set(antares) | ambiguous, error=exc)

    targets = set(fink) | set(antares)
    present, unverified = [], []
    for oid in sorted(targets):
        try:
            item = await api.get(BROKER + "/alerts/" + oid, oid=oid)
            if item is None:
                continue
            if _oid(item["dia_object_id"]) != oid:
                raise Unknown("wrong alert ID")
            present.append(oid)
        except _BAD:
            unverified.append(oid)
    report["production"] = _summary(targets, present, unverified)
    return report


async def _run(args):
    async with httpx.AsyncClient(timeout=5, headers={"User-Agent": "BinML-Rubin-check/1.0"}) as client:
        report = await probe(client, args.limit, args.tag)
    groups = ("fink_to_antares", "antares_to_fink", "production")
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        window = report.get("antares_mjd")
        bounds = f"[{window[0]}, {window[1]})" if window else "unavailable"
        print(f"Sample only at {report['utc']}  Fink {args.tag}  ANTARES MJD {bounds}")
        for group in groups:
            result = report[group]
            counts = "  ".join(f"{key} {len(result[key])}" for key in ("found", "missing", "unknown"))
            print(group, counts, result.get("error", ""))
    if any(report[k].get("error") or report[k]["unknown"] for k in groups):
        return 2
    return int(any(report[k]["missing"] for k in groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=range(1, MAX_SAMPLE + 1), default=3)
    parser.add_argument("--tag", choices=("in_tns", "extragalactic_lt20mag_candidate",
                                         "extragalactic_new_candidate", "most_likely_sn",
                                         "hostless_candidate", "mdwarf_flare"), default="in_tns")
    parser.add_argument("--json", action="store_true", help="Include exact IDs and observation window")
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
