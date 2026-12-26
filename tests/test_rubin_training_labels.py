"""Strict Rubin corpus labels and explicit historical reproduction, entirely offline."""
import json
import sqlite3
import zlib

import numpy as np
import pytest

pytest.importorskip("httpx")
from scripts import fetch_real_rubin_v21_corpus as builder


def test_specific_catalog_labels_only():
    for raw in ("SLSN-I", "slsn i", "SLSNI"):
        assert builder.map_tns_type_to_v2(raw) == "SLSN-I"
    for raw in ("SLSN-II", "SLSN", "SLSN-R", "SLSN-I?", "NOVA", "CV", "SN IAX?", "not 91bg"):
        assert builder.map_tns_type_to_v2(raw) is None
    assert builder.map_tns_type_to_v2("Dwarf Nova") == "Dwarf-Nova"
    assert builder.map_tns_type_to_v2("SN Ia-91bg-like") == "SNIa-91bg"
    assert builder.map_tns_type_to_v2("SN Ia-91T-like") == "SNIa"
    assert builder.map_tns_type_to_v2("SN II") == "SNII"
    assert builder.map_tns_type_to_v2("TDE-H-He") == "TDE"
    for raw in ("UG", "UGSS", "UGSU", "UGZ", "UGWZ"):
        assert builder.map_vsx_type_to_v2(raw) == "Dwarf-Nova"
    for raw in ("AM", "DQ", "NL/VY", "CV", "CV|QSO", "UG:", "UG/DQ", "UGLY", "NR+E", "ELL", "EP", "GDOR"):
        assert builder.map_vsx_type_to_v2(raw) is None
    assert builder.map_vsx_type_to_v2("RRAB/BL") == "RRL"
    assert builder.map_vsx_type_to_v2("EW") == "EB"
    assert builder.map_tns_type_to_v2("SLSN-II", legacy_v21=True) == "SLSN-I"
    assert builder.map_tns_type_to_v2("CV", legacy_v21=True) == "Dwarf-Nova"
    assert builder.map_vsx_type_to_v2("AM", legacy_v21=True) == "Dwarf-Nova"


def _record(oid, source, label):
    return {
        "dia_object_id": str(oid), "locus_id": f"ANT{oid}", "ra": float(oid), "dec": 0.0,
        "label": label, "label_id": builder.CLASS_TO_IDX_V2[label], "label_src": source,
        "first_mjd": 61000.0, "n_valid_obs": 2, "mjd": [61000.0, 61001.0],
        "band": ["g", "r"], "flux": [5.0, 10.0], "flux_err": [1.0, 1.0],
        "detected": [1, 1], "meta_v2": [0.0] * builder.META_DIM_LSST_V2,
    }


def test_cache_source_and_numeric_label_must_agree():
    stale = _record(1, "vsx:UG", "Dwarf-Nova")
    stale["label_id"] = builder.CLASS_TO_IDX_V2["RRL"]
    rows, _ = builder.deduplicate_and_split([
        stale, _record(2, "tns:SN II", "SNIa"), _record(3, "tns:SLSN-I", "SLSN-I")
    ])
    assert [r["dia_object_id"] for r in rows] == ["3"]


@pytest.mark.parametrize("ra1, ra2, dec", [
    (359.9995, 0.0005, 0.0),  # 3.6 arcsec across midnight in RA
    (11.0, 11.05, 89.0),     # ~3.1 arcsec despite a large RA difference
    (120.0, 300.0, -89.9995),
])
def test_spherical_dedup_keeps_preferred_source_across_ra_seam_and_poles(ra1, ra2, dec):
    a = dict(_record(1, "vsx:RRAB", "RRL"), ra=ra1, dec=dec)
    b = dict(_record(2, "tns:SN Ia", "SNIa"), ra=ra2, dec=dec)
    # The third object differs by six arcseconds in declination.
    c = dict(_record(3, "vsx:UG", "Dwarf-Nova"), ra=ra1, dec=dec + 6.0 / 3600.0)
    strict, _ = builder.deduplicate_and_split([a, b, c])
    assert [r["dia_object_id"] for r in strict] == ["2", "3"]
    legacy, _ = builder.deduplicate_and_split([a, b, c], legacy_v21=True)
    assert [r["dia_object_id"] for r in legacy] == ["2", "1", "3"]


def test_milliquas_codes_keep_their_case():
    for code in ("Q", "QX", "QR2X", "A", "ARX"):
        assert builder._valid_label(_record(1, f"milliquas:{code}", "AGN"))
    for code in ("", "q", "qX", "qR", "X", "R", "B", "KX"):
        assert not builder._valid_label(_record(1, f"milliquas:{code}", "AGN"))
    assert builder._valid_label(_record(1, "db_simbad:QSO", "AGN"))
    assert not builder._valid_label(_record(1, "db_simbad:QSO?", "AGN"))


def test_live_outburst_tag_and_unsupported_transient_are_not_labels(monkeypatch):
    loc = {"locus_id": "ANT21", "tags": ["dwarf_nova_outburst"]}
    monkeypatch.setattr(builder, "fetch_antares_locus_alerts_and_cats", lambda *a, **kw: ([], []))
    token = {
        "live_meta": {}, "n_valid": 2, "meta": np.zeros(builder.META_DIM_LSST_V2),
        "raw_photometry": {
            "mjd": [61000, 61001], "band": ["g", "r"], "flux_fluxcal": [5, 10],
            "flux_err_fluxcal": [1, 1], "detected": [1, 1],
        },
    }
    monkeypatch.setattr(builder, "tokenize_antares_v2_lsst_locus", lambda *a, **kw: token)
    assert builder.fetch_one_locus_record(loc, "dwarf_nova") is None
    token["live_meta"] = {"tns_type": "SLSN-II", "vsx_type": "UG"}
    assert builder.fetch_one_locus_record(loc, "dwarf_nova") is None
    token["live_meta"] = {"vsx_type": "UG"}
    assert builder.fetch_one_locus_record(loc, "dwarf_nova")["label_src"] == "vsx:UG"


def test_offline_build_keeps_snapshots_and_splits_and_can_replay_legacy(tmp_path, monkeypatch):
    db = tmp_path / "snapshot.db"
    cache = tmp_path / "labels.jsonl"
    monkeypatch.setattr(builder, "LIVE_DB", db)
    monkeypatch.setattr(builder, "CACHE_JSONL", cache)
    monkeypatch.setattr(builder, "OUT_DIR", tmp_path)
    monkeypatch.setattr(builder, "search_antares_loci", lambda *a, **kw: pytest.fail("network"))
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE lsst_alerts (dia_object_id TEXT, ra_deg REAL, tns_type TEXT, "
                    "vsx_type TEXT, simbad_otype TEXT, lc_blob BLOB)")
        blob = zlib.compress(json.dumps({
            "mjd": [61000, 61001], "band": ["g", "r"], "flux_fluxcal": [5, 10],
            "flux_err_fluxcal": [1, 1], "detected": [1, 1],
        }).encode())
        con.executemany("INSERT INTO lsst_alerts VALUES (?, ?, ?, ?, ?, ?)", [
            ("5", 5, "SLSN-II", None, "AGN", blob), ("6", 6, None, "AM", None, blob),
            ("7", 7, None, "UGSU", None, blob),
        ])
    con.close()
    cache.write_text("".join(json.dumps(row) + "\n" for row in [
        _record(1, "tns:SLSN-II", "SLSN-I"),
        _record(2, "vsx:UG/DQ", "Dwarf-Nova"),
        _record(3, "antares_tag:dwarf_nova_outburst", "Dwarf-Nova"),
        _record(4, "tns:SLSN-I", "SLSN-I"),
    ]))
    np.savez(tmp_path / "real_rubin_v21_corpus.npz", oids=["4"], splits=["val_cal"])
    np.savez(tmp_path / "real_rubin_v23_corpus.npz", oids=["4", "7"], splits=["val_cal", "test"])
    originals = {path: path.read_bytes() for path in tmp_path.iterdir()}
    builder.main(["--offline"])
    strict = tmp_path / "strict" / "real_rubin_v21_corpus.npz"
    with np.load(strict, allow_pickle=False) as d:
        assert dict(zip(d["oids"], d["label_src"])) == {"4": "tns:SLSN-I", "7": "db_vsx:UGSU"}
        assert dict(zip(d["oids"], d["splits"])) == {"4": "val_cal", "7": "test"}
    originals[strict] = strict.read_bytes()
    with pytest.raises(FileExistsError):
        builder.main(["--offline"])
    with pytest.raises(FileExistsError):
        builder.main(["--legacy-v21", "--output-dir", str(tmp_path)])
    builder.main(["--legacy-v21"])
    with np.load(tmp_path / "legacy-v21-replay" / "real_rubin_v21_corpus.npz", allow_pickle=False) as d:
        assert set(d["oids"]) == set("1234567")
        assert "label_src" not in d
    assert all(path.read_bytes() == data for path, data in originals.items())
