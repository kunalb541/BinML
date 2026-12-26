import json

from broker.lsst_agreement import tns_agreement


def row(name, typ="SN Ia", label="SNIa", stage="v9.1"):
    return dict(tns_name=name, tns_type=typ, display_class=label, model_stage=stage,
                conformal_set_sky_json=json.dumps(["SNIa-91bg", "SNII"]))


def test_family_counts_and_exclusions_partition_the_typed_rows():
    rows = [
        row("SN 2026a", label="SNIax"), row("2026b", "SN II", "SNIa", "v2.1"),
        row("2026c", "SN Ic-BL", "SNIbc"), row("2026d", "SLSN-II"),
        row("2026e", "CV"), row("2026f", "SN IIb"), row("", "SN Ia"),
        row("2026g", label="Flat"), row("2026h", label="Earlier score"),
        row("AT 2026i"), row("sn2026I"), row("2026j", "SN"),
    ]
    out = tns_agreement(rows)
    assert out["overall"] == dict(evaluated=3, top_match=2, in_prediction_set=2, always_Ia_match=1)
    assert out["by_family"]["Ibc"]["in_prediction_set"] == 0
    assert out["by_stage"]["v2.1"]["top_match"] == 0
    assert out["by_stage"]["v9.1"]["evaluated"] == 2
    assert out["excluded"] == dict(ambiguous_or_unsupported_type=4, deferred=1, stale=1,
                                    missing_name=1, repeated_name=2)
    assert out["typed_rows"] == out["overall"]["evaluated"] + sum(out["excluded"].values())
    assert tns_agreement(list(reversed(rows))) == out


def test_absent_labels_never_imply_perfect_accuracy():
    assert tns_agreement([])["overall"]["evaluated"] == 0
    assert tns_agreement([row("AT 2026a", "SLSN-II")])["excluded_types"] == {"SLSN-II": 1}


def test_fink_adapter_takes_only_types_for_the_latest_name():
    from pipeline.lsst.broker_adapter import from_fink_lsst_api
    from pipeline.lsst.features_lsst_v2 import from_fink_lsst_api_v2

    for tokenize in (from_fink_lsst_api, from_fink_lsst_api_v2):
        rows = [{"r:midpointMjdTai": 61000.0 + i, "r:band": "r",
                 "r:psfFlux": 5000., "r:psfFluxErr": 100.} for i in range(3)]
        rows[0].update({"f:xm_tns_fullname": "SN 2025abc", "f:xm_tns_type": "SN Ia"})
        rows[1]["f:xm_tns_type"] = "SN Ic"
        rows[2]["f:xm_tns_fullname"] = "AT 2026xyz"
        meta = tokenize(rows, include_metadata=True)["live_meta"]
        assert (meta["tns_name"], meta["tns_type"]) == ("AT 2026xyz", None)
        rows[2]["f:xm_tns_fullname"] = "AT 2025abc"
        assert tokenize(rows, include_metadata=True)["live_meta"]["tns_type"] == "SN Ia"


def test_antares_takes_the_nearest_named_pair_together():
    from broker.ingest.antares_lsst import tokenize_antares_v2_lsst_locus
    from broker.lsst_enrichment import _extract_catalog_meta

    near = {"catalog_name": "tns_public_objects", "ra": 150., "dec": 1.,
            "properties": {"name": "AT 2026xyz"}}
    far = dict(near, dec=1.001, properties={"name": "SN 2025abc", "type": "SN Ia"})
    for catalogs in ([near, far], [far, near]):
        meta = tokenize_antares_v2_lsst_locus(
            {"locus_id": "ANT2026host01", "ra": 150., "dec": 1.},
            [{"properties": {"ant_survey": 4, "lsst_diaSource_diaObjectId": 999001,
                             "lsst_diaSource_midpointMjdTai": 61390., "lsst_diaSource_band": "r",
                             "lsst_diaSource_psfFlux": 2200., "lsst_diaSource_psfFluxErr": 80.}}],
            catalogs, use_v2_meta=True,
        )["live_meta"]
        assert (meta["tns_name"], meta["tns_type"]) == ("AT 2026xyz", None)
    matches = [{"catalog": "TNS", "matched": True, "match_name": "SN 2025abc", "otype": "SN Ia"},
               {"catalog": "TNS", "matched": True, "match_name": "AT 2026xyz"}]
    assert _extract_catalog_meta(matches, []) == {"tns_name": "AT 2026xyz"}
