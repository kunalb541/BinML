"""Fetch & build a clean, zero-leakage REAL Vera C. Rubin Observatory labeled corpus for BinML-LSST v2.1 fine-tuning.

Sources (100% public, zero login):
  1. Local snapshot of live bramhaand.com DB (`tmp/lsst_v21_finetune/lsst_broker_live.db`, 12,537 real Rubin alerts)
  2. NOIRLab ANTARES v2 `tns_public_objects` matched to `properties.survey.lsst` (spectroscopic SNe, TDEs, SLSNe, CVs)
  3. NOIRLab ANTARES v2 `milliquas` matched to `properties.survey.lsst` (confirmed QSO/AGN)
  4. NOIRLab ANTARES v2 `vsx` + `dwarf_nova_outburst` matched to `properties.survey.lsst` (Galactic variables: RRL, EB, Cepheid, Delta-Scuti, Dwarf-Nova, M-dwarf)

Every row is filtered strictly to Vera C. Rubin / LSST observations (`ant_survey == 4` / `lsst_diaSource_psfFlux`),
tokenized with the exact production `tokenize_antares_v2_lsst_locus` / `tokenize_lsst_v2_lightcurve` pipeline,
and deduplicated by canonical `dia_object_id`, `locus_id`, and 5-arcsec sky cross-match.

Output:
  tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz  (clean tensors + splits + provenance)
  tmp/lsst_v21_finetune/real_rubin_v21_meta.json   (counts, split manifest, class map)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import collections
import hashlib
import json
import math
import sqlite3
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broker.ingest.antares_lsst import (
    ANTARES_V2_API_BASE,
    fetch_antares_locus_alerts_and_cats,
    tokenize_antares_v2_lsst_locus,
)
from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2, CLASS_TO_IDX_V2
from pipeline.lsst.features_lsst import MAX_SEQ_LEN_LSST as MAX_SEQ_LEN_LSST_V2
from pipeline.lsst.features_lsst_v2 import (
    META_DIM_LSST_V2,
    encode_lsst_metadata_v2,
    tokenize_lsst_v2_lightcurve,
)

OUT_DIR = ROOT / "tmp/lsst_v21_finetune"
LIVE_DB = OUT_DIR / "lsst_broker_live.db"
CACHE_JSONL = OUT_DIR / "antares_fetched_labeled.jsonl"


def map_tns_type_to_v2(t: str) -> Optional[str]:
    s = (t or "").strip().upper()
    if not s or s in ("AT", "NONE", "UNKNOWN", "-", "NAN", "OTHER", "VARSTAR", "SN", "SN I"):
        return None
    if "91BG" in s:
        return "SNIa-91bg"
    if "IAX" in s:
        return "SNIax"
    if s in ("SN IA", "SN IA-NORM", "SN IA-91T-LIKE", "SN IA-CSM", "SN IA-PEC", "SN IA-SC", "SN IA-02CX-LIKE"):
        return "SNIa"
    if s.startswith("SN IA"):
        return "SNIa"
    if s in ("SN IB", "SN IC", "SN IBC", "SN IB/C", "SN IC-BL", "SN IIB", "SN IBN", "SN ICN", "SN IB-PEC", "SN IC-PEC"):
        return "SNIbc"
    if s in ("SN II", "SN IIP", "SN IIL", "SN IIN", "SN II-P", "SN II-L", "SN II-PEC"):
        return "SNII"
    if s.startswith("SLSN"):
        return "SLSN-I"
    if s == "TDE" or s.startswith("TDE"):
        return "TDE"
    if s in ("CV", "NOVA", "DN", "DWARF NOVA"):
        return "Dwarf-Nova"
    if s in ("ILOT", "LBV", "IMPOSTOR-SN", "LRN", "GAP"):
        return "ILOT"
    if s in ("KN", "KILONOVA"):
        return "KN"
    if s in ("AGN", "QSO"):
        return "AGN"
    return None


def map_vsx_type_to_v2(v: str) -> Optional[str]:
    raw = (v or "").strip().upper()
    if not raw or raw in ("VAR", "MISC", "CST", "L", "S", "SR", "SRA", "SRB", "SRC", "SRD", "M", "LPV", "ROT", "BY", "RS", "YSO", "TTS", "BE", "GCAS", "WR"):
        return None
    tok = raw.split("|")[0].split("+")[0].split("/")[0].rstrip(":").strip()
    if tok in ("RRAB", "RRC", "RRD", "RR", "RRA", "RRB"):
        return "RRL"
    if tok in ("EW", "EA", "EB", "E", "ELL", "EP"):
        return "EB"
    if tok in ("DCEP", "DCEPS", "CWA", "CWB", "CEP", "CW", "ACEP", "BLHER", "RV", "RVA", "RVB"):
        return "Cepheid"
    if tok in ("DSCT", "HADS", "DSCTC", "SXPHE", "GDOR"):
        return "Delta-Scuti"
    if tok.startswith("UG") or tok in ("CV", "AM", "NL", "ZAND", "N", "NA", "NB", "NC", "NR", "DQ", "DN", "IBWD"):
        return "Dwarf-Nova"
    if tok in ("UV", "UVN"):
        return "M-dwarf"
    if tok in ("QSO", "BLLAC", "AGN", "FSRQ", "SY1", "SY2"):
        return "AGN"
    return None


def search_antares_loci(
    query: Dict[str, Any],
    max_loci: int = 1000,
    sort_field: str = "-properties.num_alerts",
    client: Optional[httpx.Client] = None,
) -> List[Dict[str, Any]]:
    own = client is None
    cli = client or httpx.Client(timeout=25.0, follow_redirects=True)
    out: List[Dict[str, Any]] = []
    seen = set()
    offset = 0
    page_lim = 100
    try:
        while len(out) < max_loci and offset < 9900:
            lim = min(page_lim, max_loci - len(out), 9950 - offset)
            if lim <= 0:
                break
            r = cli.get(
                f"{ANTARES_V2_API_BASE}/loci",
                params={
                    "elasticsearch_query": json.dumps(query),
                    "sort": sort_field,
                    "offset": offset,
                    "limit": lim,
                },
            )
            if r.status_code != 200:
                print(f"  WARN search status={r.status_code} offset={offset}", flush=True)
                break
            data = r.json().get("data") or []
            if not data:
                break
            offset += len(data)
            for item in data:
                loc = item.get("locus") if isinstance(item, dict) and isinstance(item.get("locus"), dict) else item
                if not isinstance(loc, dict):
                    continue
                lid = str(loc.get("locus_id") or loc.get("id") or "").strip()
                if lid and lid not in seen:
                    seen.add(lid)
                    out.append(loc)
            if len(data) < lim:
                break
    finally:
        if own:
            cli.close()
    return out


def fetch_one_locus_record(loc: Dict[str, Any], stream_tag: str) -> Optional[Dict[str, Any]]:
    lid = str(loc.get("locus_id") or loc.get("id") or "").strip()
    props = loc.get("properties") if isinstance(loc.get("properties"), dict) else {}
    ra = loc.get("ra")
    dec = loc.get("dec")
    if not lid:
        return None
    try:
        with httpx.Client(timeout=22.0, follow_redirects=True) as cli:
            alerts, cats = fetch_antares_locus_alerts_and_cats(lid, client=cli)
        loc_dict = {"locus_id": lid, "ra": ra, "dec": dec, "properties": props, "tags": loc.get("tags") or []}
        tok = tokenize_antares_v2_lsst_locus(loc_dict, alerts, cats, use_v2_meta=True)
        n_obs = int(tok.get("n_valid") or 0)
        if n_obs < 2:
            return None

        # Extract true catalog label strictly from spectroscopic / vetted catalog cross-matches
        lm = tok.get("live_meta") or {}
        tns_type = str(lm.get("tns_type") or "").strip()
        vsx_type = str(lm.get("vsx_type") or "").strip()
        has_milliquas = False
        mquas_type = ""
        for cm in cats:
            ca = cm.get("attributes") or cm
            cn = str(ca.get("catalog_name") or "").lower()
            cp = ca.get("properties") or {}
            if "tns" in cn and not tns_type:
                tns_type = str(cp.get("type") or cp.get("object_type") or cp.get("objtype") or "").strip()
            if "vsx" in cn and not vsx_type:
                vsx_type = str(cp.get("Type") or cp.get("type") or "").strip()
            if "milliquas" in cn:
                has_milliquas = True
                mquas_type = str(cp.get("broad_type") or cp.get("type") or "Q")

        label = None
        label_src = None
        # Priority 1: Spectroscopic TNS
        lbl_tns = map_tns_type_to_v2(tns_type)
        if lbl_tns:
            label = lbl_tns
            label_src = f"tns:{tns_type}"
        # Priority 2: VSX variable star catalog
        if label is None:
            lbl_vsx = map_vsx_type_to_v2(vsx_type)
            if lbl_vsx:
                label = lbl_vsx
                label_src = f"vsx:{vsx_type}"
        # Priority 3: Milliquas confirmed QSO/AGN (only when queried as AGN stream & no transient TNS)
        if label is None and has_milliquas and stream_tag == "milliquas":
            label = "AGN"
            label_src = f"milliquas:{mquas_type}"
        # Priority 4: ANTARES dwarf_nova_outburst tag
        if label is None and stream_tag == "dwarf_nova" and "dwarf_nova_outburst" in (loc.get("tags") or []):
            label = "Dwarf-Nova"
            label_src = "antares_tag:dwarf_nova_outburst"

        if label is None:
            return None

        lc = tok["raw_photometry"]
        return {
            "dia_object_id": str(lm.get("dia_object_id") or lid),
            "locus_id": lid,
            "ra": float(ra) if ra is not None else 0.0,
            "dec": float(dec) if dec is not None else 0.0,
            "first_mjd": float(min(lc["mjd"])),
            "latest_mjd": float(max(lc["mjd"])),
            "n_valid_obs": n_obs,
            "label": label,
            "label_id": int(CLASS_TO_IDX_V2[label]),
            "label_src": label_src,
            "stream_tag": stream_tag,
            "mjd": [round(float(x), 5) for x in lc["mjd"]],
            "band": list(lc["band"]),
            "flux": [round(float(x), 4) for x in lc["flux_fluxcal"]],
            "flux_err": [round(float(x), 4) for x in lc["flux_err_fluxcal"]],
            "detected": [int(bool(x)) for x in lc["detected"]],
            "meta_v2": [round(float(x), 6) for x in tok["meta"].tolist()],
        }
    except Exception:
        return None


def load_live_db_labeled() -> List[Dict[str, Any]]:
    if not LIVE_DB.exists():
        return []
    con = sqlite3.connect(str(LIVE_DB))
    con.row_factory = sqlite3.Row
    out: List[Dict[str, Any]] = []
    for r in con.execute("SELECT * FROM lsst_alerts"):
        d = dict(r)
        lbl = map_tns_type_to_v2(d.get("tns_type") or "")
        src = f"db_tns:{d.get('tns_type')}" if lbl else None
        if lbl is None:
            lbl = map_vsx_type_to_v2(d.get("vsx_type") or "")
            src = f"db_vsx:{d.get('vsx_type')}" if lbl else None
        if lbl is None:
            sim = (d.get("simbad_otype") or "").strip().upper()
            if sim in ("QSO", "AGN", "SY1", "SY2", "BLL", "BLA"):
                lbl = "AGN"
                src = f"db_simbad:{sim}"
        if lbl is None or not d.get("lc_blob"):
            continue
        lc = json.loads(zlib.decompress(d["lc_blob"]))
        mjds = lc.get("mjd") or []
        if len(mjds) < 2:
            continue
        ra = float(d.get("ra_deg") or 0.0)
        dec = float(d.get("dec_deg") or 0.0)
        pz = d.get("hostgal_photoz")
        pze = d.get("hostgal_photoz_err")
        meta = encode_lsst_metadata_v2(
            ra_deg=ra,
            dec_deg=dec,
            hostgal_photoz=float(pz) if pz is not None else None,
            hostgal_photoz_err=float(pze) if pze is not None else None,
            mwebv=None,
            hostgal_nmatch=1 if (pz is not None and float(pz) > 0) else 0,
        )
        out.append({
            "dia_object_id": str(d["dia_object_id"]),
            "locus_id": "",
            "ra": ra,
            "dec": dec,
            "first_mjd": float(min(mjds)),
            "latest_mjd": float(max(mjds)),
            "n_valid_obs": len(mjds),
            "label": lbl,
            "label_id": int(CLASS_TO_IDX_V2[lbl]),
            "label_src": src,
            "stream_tag": "live_db",
            "mjd": [round(float(x), 5) for x in mjds],
            "band": list(lc["band"]),
            "flux": [round(float(x), 4) for x in lc["flux_fluxcal"]],
            "flux_err": [round(float(x), 4) for x in lc["flux_err_fluxcal"]],
            "detected": [int(bool(x)) for x in lc["detected"]],
            "meta_v2": [round(float(x), 6) for x in meta.tolist()],
        })
    con.close()
    return out


def fetch_antares_labeled_corpus() -> List[Dict[str, Any]]:
    t0 = time.time()
    cached: Dict[str, Dict[str, Any]] = {}
    if CACHE_JSONL.exists():
        for line in CACHE_JSONL.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[rec["locus_id"]] = rec
        print(f"Loaded {len(cached)} cached ANTARES labeled records from {CACHE_JSONL}", flush=True)

    lsst_exists = {"exists": {"field": "properties.survey.lsst"}}
    fetch_plan = [
        # 1. TNS matched Rubin loci — grab up to 1,200 richest-alert TNS loci to get hundreds of spec-typed SNe/TDEs/SLSNe/CVs!
        ("tns", {"query": {"bool": {"must": [lsst_exists, {"term": {"catalogs": "tns_public_objects"}}]}} }, 1200, "-properties.num_alerts"),
        # 2. Milliquas confirmed Rubin AGN/QSOs
        ("milliquas", {"query": {"bool": {"must": [lsst_exists, {"term": {"catalogs": "milliquas"}}], "must_not": [{"term": {"catalogs": "tns_public_objects"}}]}} }, 650, "-properties.num_alerts"),
        # 3. Dwarf Novae (ANTARES curated Rubin outburst tag)
        ("dwarf_nova", {"query": {"bool": {"must": [lsst_exists, {"term": {"tags": "dwarf_nova_outburst"}}]}} }, 197, "-properties.num_alerts"),
        # 4. Additional VSX Rubin loci (diverse Galactic classes beyond the live DB)
        ("vsx", {"query": {"bool": {"must": [lsst_exists, {"term": {"catalogs": "vsx"}}], "must_not": [{"term": {"tags": "extragalactic"}}]}} }, 600, "-properties.num_alerts"),
    ]

    jobs: List[Tuple[Dict[str, Any], str]] = []
    seen_lids = set(cached.keys())
    with httpx.Client(timeout=25.0, follow_redirects=True) as cli:
        for stream_tag, query, max_n, sort_f in fetch_plan:
            loci = search_antares_loci(query, max_loci=max_n, sort_field=sort_f, client=cli)
            added = 0
            for loc in loci:
                lid = str(loc.get("locus_id") or loc.get("id") or "")
                if lid and lid not in seen_lids:
                    seen_lids.add(lid)
                    jobs.append((loc, stream_tag))
                    added += 1
            print(f"  Stream {stream_tag:12s}: found {len(loci):4d} loci ({added:4d} new to fetch)", flush=True)

    print(f"Fetching alerts + catalog matches for {len(jobs)} ANTARES loci across 10 workers...", flush=True)
    done = 0
    kept = 0
    with CACHE_JSONL.open("a") as out_f, ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_one_locus_record, loc, tag) for loc, tag in jobs]
        for fut in as_completed(futs):
            done += 1
            rec = fut.result()
            if rec is not None:
                cached[rec["locus_id"]] = rec
                out_f.write(json.dumps(rec) + "\n")
                kept += 1
            if done % 200 == 0 or done == len(jobs):
                out_f.flush()
                print(f"  Progress: {done}/{len(jobs)} fetched, +{kept} labeled ({len(cached)} total cached) [{time.time()-t0:.1f}s]", flush=True)
    return list(cached.values())


def deduplicate_and_split(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    # Prefer ANTARES-fetched records (richer catalog 15-D meta) over live_db fallback when same dia_object_id
    by_oid: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        oid = str(rec["dia_object_id"])
        prev = by_oid.get(oid)
        if prev is None:
            by_oid[oid] = rec
        else:
            # Prefer TNS over VSX/Milliquas, and ANTARES (has locus_id) over db-only
            p_tns = "tns:" in str(prev["label_src"])
            r_tns = "tns:" in str(rec["label_src"])
            if (r_tns and not p_tns) or (r_tns == p_tns and rec["n_valid_obs"] > prev["n_valid_obs"]):
                by_oid[oid] = rec

    # Spatial deduplication within 5 arcsec (~0.0014 deg) so identical sky objects can never split across train/test!
    deduped: List[Dict[str, Any]] = []
    grid: Dict[Tuple[int, int], List[Tuple[float, float, int]]] = collections.defaultdict(list)
    cell = 0.005  # ~18 arcsec grid cells
    for rec in sorted(by_oid.values(), key=lambda r: (-("tns:" in str(r["label_src"])), -r["n_valid_obs"], r["dia_object_id"])):
        ra, dec = float(rec["ra"]), float(rec["dec"])
        gx, gy = int(math.floor(ra / cell)), int(math.floor(dec / cell))
        dup = False
        cosd = max(0.05, math.cos(math.radians(dec)))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ra2, dec2, _ in grid.get((gx + dx, gy + dy), ()):
                    ddec = dec - dec2
                    dra = (ra - ra2) * cosd
                    if dra * dra + ddec * ddec < (5.0 / 3600.0) ** 2:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            idx = len(deduped)
            deduped.append(rec)
            grid[(gx, gy)].append((ra, dec, idx))

    # Assign strictly zero-leakage splits:
    # - For TNS spectroscopic objects: STRICT TEMPORAL split by `first_mjd` per class
    #   (earliest 60% train, next 15% val_select, next 15% val_cal, latest 10-20% strictly future test!)
    # - For VSX/Milliquas/Dwarf-Nova: deterministic SHA-256 hash split stratified by class (60/15/15/10)
    by_group: Dict[Tuple[bool, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for rec in deduped:
        is_tns = "tns:" in str(rec["label_src"])
        by_group[(is_tns, rec["label"])].append(rec)

    split_counts = collections.Counter()
    cls_split_counts = collections.defaultdict(lambda: collections.Counter())

    for (is_tns, cls_name), grp in by_group.items():
        if is_tns:
            # Strict temporal sort: oldest -> newest!
            grp.sort(key=lambda r: (r["first_mjd"], r["dia_object_id"]))
        else:
            grp.sort(key=lambda r: hashlib.sha256(f"v21:{r['dia_object_id']}".encode()).hexdigest())

        n = len(grp)
        if n <= 3:
            # Tiny classes (n<=3): put 1 in test, rest in train so we never fabricate fake splits
            for i, rec in enumerate(grp):
                sp = "test" if i == n - 1 else "train"
                rec["split"] = sp
        else:
            # Reserve at least 15-20% newest TNS for strictly prospective future test
            n_test = max(1, int(round(n * (0.20 if is_tns else 0.12))))
            n_val_cal = max(1, int(round(n * 0.15)))
            n_val_sel = max(1, int(round(n * 0.15)))
            n_train = max(1, n - n_test - n_val_cal - n_val_sel)
            for i, rec in enumerate(grp):
                if i < n_train:
                    sp = "train"
                elif i < n_train + n_val_sel:
                    sp = "val_select"
                elif i < n_train + n_val_sel + n_val_cal:
                    sp = "val_cal"
                else:
                    sp = "test"
                rec["split"] = sp

        for rec in grp:
            split_counts[rec["split"]] += 1
            cls_split_counts[cls_name][rec["split"]] += 1

    # Sanity check: zero dia_object_id overlap across splits
    split_oids = collections.defaultdict(set)
    for rec in deduped:
        split_oids[rec["split"]].add(rec["dia_object_id"])
    for a in ("train", "val_select", "val_cal", "test"):
        for b in ("train", "val_select", "val_cal", "test"):
            if a < b:
                assert not (split_oids[a] & split_oids[b]), f"Overlap between {a} and {b}!"

    meta = {
        "n_total": len(deduped),
        "split_counts": dict(split_counts),
        "by_class": {c: dict(cnt) for c, cnt in sorted(cls_split_counts.items())},
        "by_source_prefix": dict(collections.Counter(str(r["label_src"]).split(":")[0] for r in deduped)),
    }
    return deduped, meta


def save_tokenized_npz(records: List[Dict[str, Any]], meta: Dict[str, Any]) -> None:
    n = len(records)
    obs_feats = np.zeros((n, MAX_SEQ_LEN_LSST_V2, 9), dtype=np.float32)
    times = np.zeros((n, MAX_SEQ_LEN_LSST_V2), dtype=np.float32)
    bands = np.zeros((n, MAX_SEQ_LEN_LSST_V2), dtype=np.int16)
    valid = np.zeros((n, MAX_SEQ_LEN_LSST_V2), dtype=np.bool_)
    band_stats = np.zeros((n, 30), dtype=np.float32)
    meta_arr = np.zeros((n, META_DIM_LSST_V2), dtype=np.float32)
    labels = np.zeros((n,), dtype=np.int16)
    splits = np.empty((n,), dtype="U12")
    oids = np.empty((n,), dtype="U40")
    is_tns = np.zeros((n,), dtype=np.bool_)
    n_obs_arr = np.zeros((n,), dtype=np.int32)
    first_mjd_arr = np.zeros((n,), dtype=np.float64)

    for i, rec in enumerate(records):
        mv = np.asarray(rec["meta_v2"], dtype=np.float32)
        tok = tokenize_lsst_v2_lightcurve(
            mjd=np.asarray(rec["mjd"], dtype=np.float64),
            bands=rec["band"],
            flux=np.asarray(rec["flux"], dtype=np.float64),
            flux_err=np.asarray(rec["flux_err"], dtype=np.float64),
            detected=np.asarray(rec["detected"], dtype=np.bool_),
            meta_vec=mv,
            max_len=MAX_SEQ_LEN_LSST_V2,
        )
        obs_feats[i] = tok["obs_feats"]
        times[i] = tok["times"]
        bands[i] = tok["bands"]
        valid[i] = tok["valid"]
        band_stats[i] = tok["band_stats"]
        meta_arr[i] = tok["meta"]
        labels[i] = int(rec["label_id"])
        splits[i] = str(rec["split"])
        oids[i] = str(rec["dia_object_id"])
        is_tns[i] = ("tns:" in str(rec["label_src"]))
        n_obs_arr[i] = int(rec["n_valid_obs"])
        first_mjd_arr[i] = float(rec["first_mjd"])

    out_npz = OUT_DIR / "real_rubin_v21_corpus.npz"
    np.savez_compressed(
        out_npz,
        obs_feats=obs_feats,
        times=times,
        bands=bands,
        valid=valid,
        band_stats=band_stats,
        meta=meta_arr,
        labels=labels,
        splits=splits,
        oids=oids,
        is_tns=is_tns,
        n_obs=n_obs_arr,
        first_mjd=first_mjd_arr,
    )
    (OUT_DIR / "real_rubin_v21_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved {n} real Rubin tokenized objects -> {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db_recs = load_live_db_labeled()
    print(f"Loaded {len(db_recs)} labeled real Rubin objects from live DB snapshot.", flush=True)
    ant_recs = fetch_antares_labeled_corpus()
    print(f"Total ANTARES fetched labeled objects: {len(ant_recs)}", flush=True)
    deduped, meta = deduplicate_and_split(ant_recs + db_recs)
    save_tokenized_npz(deduped, meta)


if __name__ == "__main__":
    main()
