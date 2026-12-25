"""Offline TNS staging contracts. No public data or network access needed."""
from contextlib import contextmanager
import csv
from datetime import datetime, timedelta, timezone
import io
import json
import zipfile

import httpx
import pytest

from broker import tns_staging as tns


END = datetime(2026, 12, 25, 14, tzinfo=timezone.utc)
NOW = END + timedelta(minutes=7)
MIDNIGHT = END.replace(hour=0)
STAMP = "2026-12-25 13:00:00 - 14:00:00"
HEADER = (
    "objid,name_prefix,name,ra,declination,redshift,typeid,type,reporting_groupid,reporting_group,"
    "source_groupid,source_group,discoverydate,discoverymag,discmagfilter,filter,reporters,"
    "time_received,internal_names,Discovery_ADS_bibcode,Class_ADS_bibcodes,creationdate,lastmodified"
).split(",")
RECORD = [
    "321", "SN", "2026test", "359.999", "-1.25E-3", "0.1", "3", "SN Ia", "0", "None",
    "165", "Rubin", "2026-12-22 19:00:00.123", "19", "12", "r", "A, B\nC", "2026-12-23 11:02:01",
    "Survey123, Alt321", "discovery", "classification1, classification2",
    "2026-12-23 11:02:02", "2026-12-25 13:15:30",
]


def archive(content, name="tns_public_objects_14.csv", extra=False):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, content)
        if extra:
            z.writestr("other.csv", b"")
    return buf.getvalue()


def sample(*entries, end=END, stamp=STAMP, header=HEADER):
    out = io.StringIO(newline="")
    out.write(stamp + "\n")
    # Python 3.10 needs an escape character to write the deliberately invalid
    # NUL byte. The reader must encounter the corruption after the valid row.
    writer = csv.writer(out, quoting=csv.QUOTE_ALL, escapechar="\\", lineterminator="\n")
    if header:
        writer.writerow(header)
    writer.writerows(entries)
    return archive(out.getvalue(), tns.filename(end).removesuffix(".zip"))


def read(data, end=END):
    through, it = tns.rows(data, end, now=NOW)
    return through, list(it)


def test_filename_uses_utc_boundaries():
    assert tns.filename(None) == "tns_public_objects.csv.zip"
    assert tns.filename(END.astimezone(timezone(timedelta(hours=5, minutes=30)))) == "tns_public_objects_14.csv.zip"
    assert tns.filename(MIDNIGHT) == "tns_public_objects_00.csv.zip"
    for invalid in (END.replace(tzinfo=None), END.replace(minute=1), END.replace(microsecond=1)):
        with pytest.raises(ValueError):
            tns.filename(invalid)


def test_rows_preserve_timestamps_signs_groups_and_quoted_text():
    through, it = tns.rows(sample(RECORD), END, now=NOW)
    assert through == END and iter(it) is it
    assert list(it) == [(
        321, "SN", "2026test", 359.999, -0.00125, "SN Ia", "2026-12-22T19:00:00.123Z",
        "2026-12-23T11:02:01Z", "2026-12-25T13:15:30Z", None, "Rubin",
        "discovery", "classification1, classification2",
    )]


def test_midnight_wrap_and_real_empty_hour():
    stamp = "2026-12-24 23:00:00 - 00:00:00"
    record = RECORD.copy()
    record[22] = "2026-12-24 23:50:00"
    assert read(sample(record, end=MIDNIGHT, stamp=stamp), MIDNIGHT)[0] == MIDNIGHT
    assert read(sample(end=MIDNIGHT, stamp=stamp, header=None), MIDNIGHT) == (MIDNIGHT, [])
    with pytest.raises(tns.StaleWindow):
        read(sample(end=MIDNIGHT, stamp="2026-12-25 23:00:00 - 00:00:00", header=None), MIDNIGHT)
    with pytest.raises(ValueError):
        read(sample())  # schema without data is not a documented empty delta


@pytest.mark.parametrize("stamp", [
    "2026-12-24 13:00:00 - 14:00:00", "2026-12-25 12:00:00 - 14:00:00",
    "2026-12-25 13:00:00 - 13:59:59", "2026-12-25 14:00:00", "error", "",
])
def test_reject_wrong_or_stale_hour_including_when_empty(stamp):
    with pytest.raises(ValueError):
        read(sample(stamp=stamp, header=None))


def test_reject_future_hour():
    with pytest.raises(ValueError):
        tns.rows(sample(RECORD), END, now=END - timedelta(seconds=1))


@pytest.mark.parametrize("days", [0, 1])
def test_snapshot_uses_nominal_midnight_including_generation_lag(days):
    day = MIDNIGHT - timedelta(days=days)
    record = RECORD.copy()
    for col in (7, 12, 17, 19, 20):
        record[col] = ""
    record[22] = f"{day:%Y-%m-%d} 00:05:07"
    through, values = read(sample(record, end=None, stamp=f"{day:%Y-%m-%d} 00:00:00"), None)
    assert through == day and values[0][5:8] == (None, None, None)
    assert values[0][8] == f"{day:%Y-%m-%d}T00:05:07Z"


@pytest.mark.parametrize("stamp", [
    "2026-12-26 00:00:00", "2026-12-23 00:00:00", "2026-12-25 01:00:00", STAMP,
])
def test_reject_wrong_snapshot(stamp):
    with pytest.raises(ValueError):
        read(sample(RECORD, end=None, stamp=stamp), None)


def test_empty_catalog_and_partial_or_changed_schema_fail():
    for header in (HEADER, None):
        with pytest.raises(ValueError):
            read(sample(end=None, stamp="2026-12-25 00:00:00", header=header), None)
    for data in (sample(RECORD[:-1]), sample(RECORD + ["other"]), sample(RECORD, header=HEADER[::-1]),
                 sample(RECORD, header=HEADER[:-1] + ["creationdate"]), sample(RECORD, RECORD)):
        with pytest.raises(ValueError):
            read(data)


@pytest.mark.parametrize(("col", "value"), [
    (0, "0"), (0, "123.0"), (0, str(2**63)), (0, "001"), (1, ""), (2, "../name"),
    (3, "NaN"), (3, "-0.5"), (3, "360"), (4, "Inf"), (4, "-90.1"), (4, "91"),
    (7, "type\x00"), (9, "x" * 1025), (12, "2026-02-29 12:30:00"), (17, "bad"),
    (22, ""), (22, "2026-12-25 14:00:01"), (22, "2026-12-25 12:59:59"),
])
def test_bad_row_fails_at_consumption(col, value):
    bad = RECORD.copy()
    bad[0] = "322"
    bad[2] = "2026other"
    bad[col] = value
    _, it = tns.rows(sample(RECORD, bad), END, now=NOW)
    assert next(it)[0] == 321
    with pytest.raises(ValueError):
        next(it)


def test_archive_identity_integrity_and_bounds(monkeypatch):
    good = sample(RECORD)
    corrupted = bytearray(good)
    corrupted[corrupted.index(b"PK\x01\x02") + 16] ^= 1  # central directory CRC
    for body in (b"<html>blocked</html>", good[:-1], corrupted, archive(STAMP, extra=True),
                 archive(STAMP, "../tns_public_objects_14.csv"), archive(STAMP, "tns_public_objects_13.csv"),
                 archive(STAMP + "\n" + "x" * (tns._MAX_LINE + 1) + "\n"),
                 archive(STAMP.encode() + b"\n\xff\n")):
        with pytest.raises(ValueError):
            read(bytes(body))
    monkeypatch.setattr(tns, "_MAX_CSV", 256)
    with pytest.raises(ValueError):
        read(good)


def fake_http(monkeypatch, chunks, status=200, **headers):
    calls = []

    @contextmanager
    def stream(method, url, **kwargs):
        calls.append((method, url, kwargs))
        yield httpx.Response(status, request=httpx.Request(method, url), headers=headers,
                             stream=httpx.ByteStream(b"".join(chunks)))

    monkeypatch.setattr(httpx, "stream", stream)
    return calls


@pytest.mark.parametrize("end", [END, None])
def test_download_uses_exact_named_guest_header_and_fixed_url(monkeypatch, end):
    calls = fake_http(monkeypatch, [b"zip"], **{"content-length": "3"})
    name = tns.filename(end)
    guest = 'Test "A" Observer'
    assert tns.download(name, guest) == b"zip"
    method, url, opts = calls.pop()
    assert method == "GET" and url == "https://www.wis-tns.org/sites/default/files/tns_public_objects/" + name
    assert opts["follow_redirects"] is False and opts["timeout"] > 0
    assert opts["headers"]["Cache-Control"] == "no-cache"
    marker = opts["headers"]["User-Agent"]
    assert marker.startswith("tns_marker{")
    assert json.loads(marker[10:]) == {"tns_id": 0, "type": "guest", "name": guest}
    for bad in ("../" + name, name + "?a", "tns_public_objects_24.csv.zip", "https://example.org/"):
        with pytest.raises(ValueError):
            tns.download(bad, guest)
    for bad_guest in ("", " ", "invalid\r\nheader"):
        with pytest.raises(ValueError):
            tns.download(name, bad_guest)
    assert not calls


@pytest.mark.parametrize("status", [206, 302, 403, 429, 503])
def test_download_rejects_partial_redirects_and_errors(monkeypatch, status):
    calls = fake_http(monkeypatch, [b"not a file"], status)
    with pytest.raises(httpx.HTTPStatusError) as exc:
        tns.download(tns.filename(None), "Test Observer")
    assert exc.value.response.status_code == status and len(calls) == 1
    assert "Test Observer" not in str(exc.value)


def test_download_rejects_short_large_and_late_responses(monkeypatch):
    monkeypatch.setattr(tns, "_MAX_ZIP", 4)
    for body, headers in ((b"", {}), (b"hi", {"content-length": "3"}), (b"large", {}),
                          (b"hi", {"content-range": "bytes 0-1/3"}), (b"hi", {"content-encoding": "gzip"})):
        fake_http(monkeypatch, [body], **headers)
        with pytest.raises(ValueError):
            tns.download(tns.filename(None), "Test Observer")
    fake_http(monkeypatch, [b"zip"])
    ticks = iter([0, 91])
    monkeypatch.setattr(tns.time, "monotonic", lambda: next(ticks))
    with pytest.raises(httpx.TimeoutException):
        tns.download(tns.filename(None), "Test Observer")
