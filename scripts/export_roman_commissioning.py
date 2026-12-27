"""Build the small read-only Roman archive bundled with the dashboard.

Run from the repo root with a directory of STScI source catalogs. Download
the exact public files in the snapshot with --download. They stay outside Git.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import urllib.request

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

URL = "https://stpubdata.s3.us-east-1.amazonaws.com/roman/public/1054/L4/"
FILE = re.compile(r"r0105402002\d{6}(\d{3})_\d{4}_wfi01_(f146|f087|f213)_cat\.parquet")
COLUMNS = ["label", "ra_psf", "dec_psf", "psf_flux", "psf_flux_err", "psf_flags", "warning_flags", "nn_distance", "image_flags"]
DEFAULT = Path(__file__).resolve().parents[1] / "broker/web/roman-1054.json"
EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)


def field_one(name):
    match = FILE.fullmatch(name)
    return bool(match and int(match[1]) % 6 == 1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(cache):
    catalog = json.loads(DEFAULT.read_text())
    cache.mkdir(parents=True, exist_ok=True)
    for exposure in catalog["exposures"]:
        name = exposure["file"]
        if not field_one(name):
            raise ValueError("Unexpected catalog path")
        path = cache / name
        if not path.exists():
            with urllib.request.urlopen(URL + name, timeout=90) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != exposure["sha256"]:
                raise ValueError(f"Product changed on MAST: {name}")
            path.write_bytes(raw)
        if digest(path) != exposure["sha256"]:
            raise ValueError(f"Check local catalog: {name}")


def read(path):
    table = pq.read_table(path, columns=COLUMNS, use_threads=False)
    meta = table.schema.metadata
    def field(key):
        return meta[("roman.meta." + key).encode()].decode()
    def time_of(key):
        stamp = datetime.fromisoformat(field("exposure." + key).replace("Z", "+00:00"))
        return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)
    begin, end = time_of("start_time"), time_of("end_time")
    mid = begin + (end - begin) / 2
    band = field("instrument.optical_element")
    if (field("instrument.detector") != "WFI01" or band.lower() != FILE.fullmatch(path.name)[2]
            or not 0 < (end - begin).total_seconds() < 120 or mid.date().isoformat() not in
            ("2026-09-29", "2026-09-30")):
        raise ValueError(f"Unexpected observation: {path.name}")
    for key, unit in [("psf_flux", b"nJy"), ("psf_flux_err", b"nJy"), ("nn_distance", b"arcsec")]:
        if table.schema.field(key).metadata[b"unit"] != unit:
            raise ValueError(f"Unexpected {key} unit")
    values = {col: table[col].to_numpy() for col in COLUMNS}
    if len(np.unique(values["label"])) != len(values["label"]):
        raise ValueError(f"Ambiguous source labels: {path.name}")
    ok = np.isfinite(np.column_stack(list(values.values()))).all(axis=1)
    ok &= (values["psf_flags"] == 0) & (values["warning_flags"] == 0)
    ok &= (values["psf_flux"] > 0) & (values["psf_flux_err"] > 0) & (values["nn_distance"] >= 0.6)
    if not ok.any():
        raise ValueError(f"No isolated stars: {path.name}")
    entry = {"file": path.name, "sha256": digest(path), "filter": band,
             "mjd": round((mid - EPOCH).total_seconds()/86400, 9)}
    return entry, {col: values[col][ok] for col in COLUMNS}


def unique_matches(ref, points):
    """Align pointing translations and keep reciprocal matches within 50 mas."""
    distance, j = cKDTree(points).query(ref, distance_upper_bound=.3)
    align = np.isfinite(distance)
    if align.sum() < 100:
        raise ValueError("Too few reference pairs to align the field")
    shifted = points - np.median(points[j[align]] - ref[align], axis=0)
    distance, j = cKDTree(shifted).query(ref, distance_upper_bound=.05)
    i = np.flatnonzero(np.isfinite(distance))
    _, reverse = cKDTree(ref).query(shifted[j[i]])
    i = i[reverse == i]
    return i, j[i]


def build(cache, field_dir=None):
    paths = sorted(p for p in cache.glob("*.parquet") if field_one(p.name))
    if len(paths) != 45:
        raise ValueError(f"Expected 45 catalogs, found {len(paths)}")
    observations = sorted([read(p) for p in paths], key=lambda row: row[0]["mjd"])
    meta = [e for e, _ in observations]
    if (Counter(e["filter"] for e in meta) != {"F146": 35, "F087": 5, "F213": 5}
            or len({e["mjd"] for e in meta}) != 45 or meta[0]["filter"] != "F146"):
        raise ValueError("Incorrect filter sequence or duplicated times")
    ref = observations[0][1]
    ra, dec = np.median(ref["ra_psf"]), np.median(ref["dec_psf"])
    def xy(cat):
        return np.column_stack(((cat["ra_psf"] - ra)*np.cos(np.deg2rad(dec)), cat["dec_psf"] - dec))*3600
    reference = xy(ref)
    matches = np.full((len(reference), len(meta)), -1, dtype=int)
    for k, (_, cat) in enumerate(observations):
        i, j = unique_matches(reference, xy(cat))
        matches[i, k] = j
    bands = np.array([e["filter"] for e in meta])
    eligible = (matches[:, 0] == np.arange(len(reference)))
    for band, minimum in (("F146", 28), ("F087", 2), ("F213", 2)):
        eligible &= (matches[:, bands == band] >= 0).sum(axis=1) >= minimum
    pool = np.flatnonzero(eligible)
    pool = pool[np.argsort(ref["label"][pool])]
    if len(pool) < 128:
        raise ValueError(f"Insufficient three-filter coverage: {len(pool)}")
    selected = np.random.default_rng(1054).choice(pool, 128, replace=False)
    def source(i, flags=False):
        # Each tuple identifies a specific referenceable catalog row. Tabulated
        # flux and reported uncertainty are in nJy, without any renormalization.
        rows = []
        for k, idx in enumerate(matches[i]):
            if idx < 0:
                continue
            cat = observations[k][1]
            rows.append([k, int(cat["label"][idx]), round(float(cat["psf_flux"][idx]), 3),
                         round(float(cat["psf_flux_err"][idx]), 3)])
            if flags:
                rows[-1].append(int(cat["image_flags"][idx]))
        return {"label": int(ref["label"][i]), "ra": round(float(ref["ra_psf"][i]), 8),
                "dec": round(float(ref["dec_psf"][i]), 8), "points": rows}

    sources = [source(i) for i in selected]
    if field_dir is not None:
        # Keep the original sample byte-identical. Publish a compact index and
        # individually addressable pages for the full three-filter selection.
        if meta != json.loads(DEFAULT.read_text())["exposures"]:
            raise ValueError("Input exposure manifest differs from the published sample")
        field_dir.mkdir(parents=True, exist_ok=False)
        index = []
        size = 128
        for start in range(0, len(pool), size):
            page = []
            for i in pool[start:start + size]:
                star = source(i, flags=True)
                mags = [31.4 - 2.5 * np.log10(r[2]) for r in star["points"] if meta[r[0]]["filter"] == "F146"]
                index.append([star["label"], star["ra"], star["dec"], round(float(np.median(mags)), 3)])
                page.append([star["label"], star["points"]])
            write_json(field_dir / f"{start // size}.json", page)
        write_json(field_dir / "index.json", {"program": 1054, "detector": "WFI01", "field": 1,
                   "eligible": len(pool), "exposures": meta, "page_size": size, "index": index})
    return {"program": 1054, "detector": "WFI01", "field": 1, "eligible": len(pool),
            "exposures": meta, "sources": sorted(sources, key=lambda row: row["label"])}


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--field-dir", type=Path, help="New directory for the complete field index and pages")
    opts = parser.parse_args()
    if opts.download:
        download(opts.cache)
    sample = build(opts.cache, opts.field_dir)
    write_json(opts.output, sample)
    print("Eligible", sample["eligible"], "sampled", len(sample["sources"]))


if __name__ == "__main__":
    main()
