"""Read only the public TNS staged object catalog and UTC hourly updates.

https://www.wis-tns.org/content/tns-getting-started#Daily%20CSV%20staging
The caller owns scheduling and must exhaust the rows before committing the cursor.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import io
import json
import re
import time
from typing import Iterator
import zipfile
import zlib

import httpx

_BASE = "https://www.wis-tns.org/sites/default/files/tns_public_objects/"
_FULL = "tns_public_objects.csv.zip"
_HOURLY = re.compile(r"tns_public_objects_(?:[01][0-9]|2[0-3])\.csv\.zip")
_MAX_ZIP = 32 * 1024 * 1024
_MAX_CSV = 256 * 1024 * 1024
_MAX_LINE = 64 * 1024
_FIELDS = (
    "objid name_prefix name ra declination redshift typeid type reporting_groupid reporting_group "
    "source_groupid source_group discoverydate discoverymag discmagfilter filter reporters "
    "time_received internal_names Discovery_ADS_bibcode Class_ADS_bibcodes creationdate lastmodified"
).split()
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?")
_COORD = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


class StaleWindow(ValueError):
    """An hourly archive is still serving a different UTC interval."""


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("TNS dates must be timezone aware")
    return value.astimezone(timezone.utc)


def filename(end: datetime | None) -> str:
    if end is None:
        return _FULL
    end = _utc(end)
    if end.minute or end.second or end.microsecond:
        raise ValueError("Expected a UTC hour boundary")
    return f"tns_public_objects_{end:%H}.csv.zip"


def download(name: str, guest_name: str) -> bytes:
    """One bounded GET. Never send the guest marker to a redirect target."""
    if name != _FULL and not _HOURLY.fullmatch(name):
        raise ValueError("Unexpected TNS filename")
    if (not isinstance(guest_name, str) or not guest_name.strip()
            or not guest_name.isprintable() or len(guest_name) > 200):
        raise ValueError("Invalid TNS guest name")
    marker = json.dumps({"tns_id": 0, "type": "guest", "name": guest_name.strip()}, separators=(",", ":"))
    # TNS rotates both the hourly and daily archives at fixed URLs. Ask
    # intermediaries to revalidate any cached copy. The CSV timestamp still
    # decides coverage, even for a successful HTTP response.
    headers = {"User-Agent": "tns_marker" + marker, "Accept-Encoding": "identity",
               "Cache-Control": "no-cache"}
    limit = _MAX_ZIP if name == _FULL else _MAX_ZIP // 8
    deadline = time.monotonic() + (90 if name == _FULL else 20)
    with httpx.stream("GET", _BASE + name, headers=headers, timeout=10.0, follow_redirects=False) as r:
        if r.status_code != 200:
            raise httpx.HTTPStatusError(f"TNS HTTP {r.status_code}", request=r.request, response=r)
        if "content-range" in r.headers or r.headers.get("content-encoding", "identity").lower() != "identity":
            raise ValueError("Unexpected TNS response encoding or range")
        size = r.headers.get("content-length")
        if size is not None and (not re.fullmatch("[0-9]{1,10}", size) or not 0 < int(size) <= limit):
            raise ValueError("Invalid TNS content length")
        data = bytearray()
        for chunk in r.iter_raw():
            if time.monotonic() >= deadline:
                raise httpx.TimeoutException("TNS download deadline exceeded")
            if len(data) + len(chunk) > limit:
                raise ValueError("Oversized TNS download")
            data.extend(chunk)
        if not data or (size is not None and len(data) != int(size)):
            raise ValueError("Incomplete TNS download")
        return bytes(data)


def _timestamp(value: str) -> datetime:
    if not _DATE.fullmatch(value):
        raise ValueError("Invalid TNS date format")
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def _iso(value: str) -> str | None:
    if not value:
        return None
    _timestamp(value)
    return value.replace(" ", "T") + "Z"


def _metadata(value: str) -> str | None:
    if len(value) > 1024 or (value and not value.isprintable()):
        raise ValueError("Invalid TNS metadata")
    return None if value in ("", "None") else value


def _row(fields, start, through):
    if len(fields) != len(_FIELDS):
        raise ValueError("Unexpected TNS field count")
    ident, prefix, name, ra_text, dec_text = fields[:5]
    if (not re.fullmatch(r"[1-9][0-9]{0,18}", ident) or int(ident) >= 2**63
            or not re.fullmatch("[A-Za-z]{1,16}", prefix)
            or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}", name)):
        raise ValueError("Invalid TNS object identity")
    if not _COORD.fullmatch(ra_text) or not _COORD.fullmatch(dec_text):
        raise ValueError("Invalid TNS coordinates")
    ra, dec = float(ra_text), float(dec_text)
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError("TNS coordinates out of range")
    modified = _timestamp(fields[22])
    if start is not None and not start <= modified <= through:
        raise ValueError("TNS row outside requested interval")
    return (int(ident), prefix, name, ra, dec, _metadata(fields[7]), _iso(fields[12]),
            _iso(fields[17]), fields[22].replace(" ", "T") + "Z", _metadata(fields[9]),
            _metadata(fields[11]), _metadata(fields[19]), _metadata(fields[20]))


def _lines(stream):
    # Quoted reporter lists can span physical lines. Let csv.reader handle those.
    while line := stream.readline(_MAX_LINE + 1):
        if len(line) > _MAX_LINE or b"\x00" in line or not line.endswith(b"\n"):
            raise ValueError("Invalid or truncated TNS record")
        yield line.decode("utf-8")


def _read(data, end, now):
    expected = filename(end).removesuffix(".zip")
    full = end is None
    if len(data) > (_MAX_ZIP if full else _MAX_ZIP // 8):
        raise ValueError("Oversized TNS archive")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) != 1 or entries[0].orig_filename != expected:
                raise ValueError("Unexpected TNS archive members")
            member = entries[0]
            if (member.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED)
                    or member.flag_bits & 1 or not 0 < member.file_size <= (_MAX_CSV if full else _MAX_CSV // 8)):
                raise ValueError("Unsupported TNS archive member")
            with archive.open(member) as stream:
                stamp = stream.readline(64).decode("ascii").rstrip("\r\n")
                if full:
                    through = _timestamp(stamp)
                    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
                    if through not in (today, today - timedelta(days=1)):
                        raise ValueError("Stale or invalid TNS full snapshot")
                    start = None
                else:
                    through = _utc(end)
                    start = through - timedelta(hours=1)
                    if through > now:
                        raise ValueError("Requested TNS interval is in the future")
                    if stamp != f"{start:%Y-%m-%d %H:00:00} - {through:%H:00:00}":
                        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8} - [0-9:]{8}", stamp):
                            raise ValueError("Invalid TNS interval header")
                        raise StaleWindow("Wrong TNS hourly interval")
                reader = csv.reader(_lines(stream), strict=True)
                header = next(reader, None)
                # Empty TNS hourly updates contain just the interval line.
                if header is None and not full and stream.tell() == member.file_size:
                    yield through
                    return
                if header != _FIELDS:
                    raise ValueError("Unexpected TNS CSV schema")
                yield through
                seen = set()
                for fields in reader:
                    row = _row(fields, start, through)
                    if row[0] in seen or len(seen) >= (500_000 if full else 50_000):
                        raise ValueError("Duplicate or excessive TNS entries")
                    seen.add(row[0])
                    yield row
                if not seen or stream.tell() != member.file_size:
                    raise ValueError("Empty or incomplete TNS CSV")
    except (zipfile.BadZipFile, zlib.error, csv.Error, EOFError, UnicodeError, NotImplementedError) as exc:
        raise ValueError("Invalid TNS archive or CSV") from exc


def rows(data: bytes, end: datetime | None, *, now: datetime) -> tuple[datetime, Iterator[tuple]]:
    """Return the UTC upper boundary and a lazy, validated stream of catalog tuples.

    ZIP integrity and row validation finish only when the iterator is exhausted.
    Full exports can include updates during file generation after nominal midnight.
    """
    records = _read(data, end, _utc(now))
    return next(records), records
