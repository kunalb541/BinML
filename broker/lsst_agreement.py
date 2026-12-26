"""Retrospective Rubin family agreement for already associated upstream TNS names."""

from collections import Counter
import json
import re

# Restrict the denominator to unambiguous mappings for this model vocabulary.
# Group Ia subclasses explicitly. A generic CV is not a dwarf-nova label.
_FAMILIES = {
    "Ia": (("SN IA", "SNIA", "SN IA-91T-LIKE", "SN IA-91BG-LIKE", "SN IA-CSM",
            "SN IA-SC", "SN IA-PEC", "SN IA-NORM", "SN IAX"), ("SNIa", "SNIa-91bg", "SNIax")),
    "II": (("SN II", "SNII", "SN IIL", "SN IIP", "SN IIN", "SN II-P", "SN II-L"), ("SNII",)),
    "Ibc": (("SN IB", "SN IC", "SN IBC", "SN IB/C", "SN IC-BL"), ("SNIbc",)),
    "SLSN-I": (("SLSN-I",), ("SLSN-I",)),
    "TDE": (("TDE",), ("TDE",)),
    "AGN": (("AGN", "QSO"), ("AGN",)),
    "Dwarf-Nova": (("DN", "DWARF NOVA"), ("Dwarf-Nova",)),
    "KN": (("KN", "KILONOVA"), ("KN",)),
    "Microlensing": (("MICROLENSING",), ("uLens-Single", "uLens-Binary")),
}
_FAMILY_BY_TYPE = {t: k for k, (types, _) in _FAMILIES.items() for t in types}


def _name(value):
    # AT and SN prefixes can change while the same TNS designation is retained.
    return re.sub(r"^(?:AT|SN)\s*(?=\d{4})", "", (value or "").strip().upper())


def tns_agreement(rows):
    """Each typed record either contributes once or has one explicit exclusion."""
    names = Counter(_name(r["tns_name"]) for r in rows)
    excluded = Counter()
    unmatched_types = Counter()
    by_stage, by_family = {}, {}
    total = {}

    def add(bucket, pred, family, covered):
        bucket["evaluated"] = bucket.get("evaluated", 0) + 1
        bucket["top_match"] = bucket.get("top_match", 0) + int(pred in _FAMILIES[family][1])
        bucket["in_prediction_set"] = bucket.get("in_prediction_set", 0) + int(covered)
        bucket["always_Ia_match"] = bucket.get("always_Ia_match", 0) + int(family == "Ia")

    for r in rows:
        typ = " ".join(r["tns_type"].upper().split())
        family = _FAMILY_BY_TYPE.get(typ)
        name = _name(r["tns_name"])
        if not name:
            excluded["missing_name"] += 1
        elif names[name] > 1:
            excluded["repeated_name"] += 1
        elif not family:
            excluded["ambiguous_or_unsupported_type"] += 1
            unmatched_types[typ] += 1
        elif r["display_class"] == "Flat":
            excluded["deferred"] += 1
        elif r["display_class"] == "Earlier score":
            excluded["stale"] += 1
        else:
            stage = r["model_stage"] or "unknown"
            cset = json.loads(r["conformal_set_sky_json"])
            covered = any(c in cset for c in _FAMILIES[family][1])
            for bucket in (total, by_stage.setdefault(stage, {}), by_family.setdefault(family, {})):
                add(bucket, r["display_class"], family, covered)
    return {
        "interpretation": "Retrospective family agreement with stored upstream TNS types. "
                          "Development overlap and prediction timing are unknown.",
        "prior": "sky", "typed_rows": len(rows), "excluded": dict(excluded),
        "excluded_types": dict(unmatched_types),
        "overall": total or dict(evaluated=0, top_match=0, in_prediction_set=0, always_Ia_match=0),
        "by_stage": by_stage, "by_family": by_family,
    }
