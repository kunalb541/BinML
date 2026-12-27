"""Offline checks for the program 1054 snapshot and its photometry caveat."""
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median

import pytest


@pytest.fixture(scope="module")
def archive():
    path = Path(__file__).resolve().parents[1] / "broker" / "web" / "roman-1054.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_roman_exposure_manifest(archive):
    assert (archive["program"], archive["field"], archive["detector"]) == (1054, 1, "WFI01")
    exposures = archive["exposures"]
    assert [e["filter"] for e in exposures] == ["F146"] * 35 + ["F087"] * 5 + ["F213"] * 5
    for key in ("file", "sha256", "mjd"):
        assert len({e[key] for e in exposures}) == 45
    times = [e["mjd"] for e in exposures]
    assert times == sorted(times)
    # Native exposure start/end midpoints, assuming UTC. F146 crosses midnight.
    assert (times[0], times[34], times[-1]) == (61312.832730509, 61313.056333611, 61313.138133148)
    for e in exposures:
        match = re.fullmatch(
            r"r0105402002[0-9]{6}([0-9]{3})_[0-9]{4}_wfi01_(f146|f087|f213)_cat\.parquet", e["file"]
        )
        assert match and int(match[1]) % 6 == 1 and match[2].upper() == e["filter"]
        assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"])


def test_roman_source_coverage_and_unique_detections(archive):
    assert archive["eligible"] == 9839
    sources = archive["sources"]
    assert len(sources) == len({s["label"] for s in sources}) == 128
    used = set()
    totals = Counter()
    for source in sources:
        assert 268.40 < source["ra"] < 268.61 and -28.81 < source["dec"] < -28.63
        points = source["points"]
        assert points[0][:2] == [0, source["label"]]
        counts = Counter()
        previous = -1
        for index, label, flux, error in points:
            assert type(index) is int and previous < index < len(archive["exposures"])
            previous = index
            assert type(label) is int and label > 0
            assert (index, label) not in used
            used.add((index, label))
            assert all(math.isfinite(value) and value > 0 and value == round(value, 3)
                       for value in (flux, error))
            counts[archive["exposures"][index]["filter"]] += 1
        assert counts["F146"] >= 28 and counts["F087"] >= 2 and counts["F213"] >= 2
        totals.update(counts)
    assert totals == {"F146": 4328, "F087": 597, "F213": 624}


def test_roman_native_catalog_values(archive):
    # Independent checks against WFI01 Parquet rows in the first and last exposures.
    source = next(s for s in archive["sources"] if s["label"] == 397)
    assert (source["ra"], source["dec"]) == (268.48201395, -28.67404012)
    assert source["points"][0] == [0, 397, 623172.938, 952.216]
    assert source["points"][-1] == [44, 12236, 826571.125, 2329.464]


def test_roman_first_exposure_and_uncertainty_note(archive):
    offsets, scatter, errors = [], [], []
    for source in archive["sources"]:
        rows = [(flux, err) for k, _, flux, err in source["points"]
                if archive["exposures"][k]["filter"] == "F146"]
        first, *later = [31.4 - 2.5 * math.log10(f) for f, _ in rows]
        baseline = median(later)
        offsets.append(first - baseline)
        scatter.append(1.4826 * median(abs(m - baseline) for m in later))
        errors.extend(2.5 / math.log(10) * err / f for f, err in rows[1:])
    assert sum(offset > 0 for offset in offsets) == 109
    assert round(median(offsets), 3) == 0.112
    assert round(median(scatter), 4) == 0.0190
    assert round(median(errors), 4) == 0.0021


def test_roman_full_field_pages_and_masks(archive):
    import hashlib
    root = Path(__file__).resolve().parents[1] / "broker/web/roman-field"
    manifest = json.loads((root / "index.json").read_text())
    assert manifest["exposures"] == archive["exposures"]
    index = manifest["index"]
    assert len(index) == manifest["eligible"] == 9839 and manifest["page_size"] == 128
    labels = ",".join(str(s[0]) for s in index)
    assert hashlib.sha256(labels.encode()).hexdigest() == "02bba2cbc9970fcf26624d994569a2393a9f69b509c991ae352069e44c2c8397"
    sample = {star["label"]: star for star in archive["sources"]}
    seen = [set() for _ in range(45)]
    offsets, masks = [], 0
    for start in range(0, len(index), 128):
        batch = json.loads((root / f"{start // 128}.json").read_text())
        assert len(batch) == min(len(index) - start, 128)
        for i, (label, rows) in enumerate(batch):
            ref, ra, dec, mag = index[start + i]
            assert ref == label and rows[0][:2] == [0, label]
            if label in sample:
                original = sample.pop(label)
                assert (original["ra"], original["dec"]) == (ra, dec)
                assert [r[:4] for r in rows] == original["points"]
            if label == 21:
                assert rows[0] == [0, 21, 765388.75, 1051.51, 4102]
            if label == 29206:
                assert [35, 28388, 37293.137, 276.691, 0] in rows
            mags = []
            prev = -1
            for k, lid, value, error, flags in rows:
                assert prev < k < 45 and lid not in seen[k]
                prev = k
                seen[k].add(lid)
                assert type(flags) is int and flags >= 0
                masks += flags != 0
                assert 0 < value < math.inf and 0 < error < math.inf
                if k < 35:
                    mags.append(31.4 - 2.5 * math.log10(value))
            assert abs(mag - median(mags)) < 0.000501
            assert len(mags) >= 28 and sum(35 <= r[0] < 40 for r in rows) >= 2
            assert sum(r[0] >= 40 for r in rows) >= 2
            offsets.append(mags[0] - median(mags[1:]))
    assert not sample and masks == 411393
    assert [sum(map(len, group)) for group in (seen[:35], seen[35:40], seen[40:])] == [330782, 45260, 48298]
    assert round(median(offsets), 3) == 0.103 and sum(x > 0 for x in offsets) == 8443
