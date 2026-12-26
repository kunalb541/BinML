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
