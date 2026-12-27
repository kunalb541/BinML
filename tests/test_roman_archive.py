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
