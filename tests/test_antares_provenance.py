"""Offline, ID-only reconstruction against a complete ANTARES direct-locus history."""
from copy import deepcopy
import math

import pytest

from broker.ingest.antares_lsst import tokenize_antares_v2_lsst_locus
from broker.ingest.antares_provenance import recover_ids


LID = "ANT2026provenance"
OID, OTHER = "170028513377124457", "170028513377124458"
S1, S2, S3 = "170046102328312030", "170046102328312031", "170046102328312032"
MJD = 61094.17729944256


def point(sid, flux, *, oid=OID, epoch=MJD):
    return dict(id="lsst:" + sid, mjd=epoch, properties=dict(
        ant_survey=4, lsst_diaSource_midpointMjdTai=epoch, lsst_diaSource_band="i",
        lsst_diaSource_psfFlux=flux, lsst_diaSource_psfFluxErr=121.234,
        lsst_diaSource_diaSourceId=int(sid), lsst_diaSource_diaObjectId=int(oid),
        lsst_diaObject_diaObjectId=oid,
    ))


def locus(rows, ids=(OID,)):
    newest = max(rows, key=lambda row: row["mjd"])
    props = dict(num_alerts=len(rows), newest_alert_id=newest["id"],
                 newest_alert_observation_time=newest["mjd"], survey={"lsst": {"dia_object_id": list(ids)}})
    return dict(id=LID, ra=85.0, dec=12.0, internal_properties=props)


def legacy(rows):
    # Use the real ingestion conversion and storage rounding. Deliberately omit IDs.
    phot = tokenize_antares_v2_lsst_locus(locus(rows), rows, require_complete=True)["raw_photometry"]
    return {k: v for k, v in phot.items() if k not in ("point_dia_object_id", "dia_source_id")}


@pytest.fixture
def history():
    rows = [point(S1, -7095.2900390625), point(S2, 500.6, epoch=MJD + 1)]
    return legacy(rows), locus(rows), rows


def test_preserves_every_measurement_and_joins_by_value_in_stored_order(history):
    phot, _, rows = history
    phot.update(extra={"opaque": [1, 2]}, dia_source_id=[None, S2], point_dia_object_id=[int(OID), None])
    rows.reverse()
    rows.append(dict(id="ztf:1", mjd=MJD + 2, properties={"ant_survey": 2}))
    loc = locus(rows)
    before = deepcopy((phot, loc, rows))
    linked = recover_ids(LID, OID, phot, loc, rows)
    assert linked == dict(phot, dia_source_id=[S1, S2], point_dia_object_id=[OID, OID])
    assert linked is not phot and (phot, loc, rows) == before
    assert recover_ids(LID, OID, linked, loc, rows) == linked


def test_same_band_and_time_means_neither_same_source_nor_same_object():
    rows = [point(S1, -7095.2900390625), point(S2, -7087.8310546875)]
    phot = legacy(rows)
    rows.append(point(S3, 7095.2900390625, oid=OTHER))
    loc = locus(rows, (OTHER, OID))
    assert recover_ids(LID, OID, phot, loc, rows)["dia_source_id"] == [S1, S2]
    # Same total number of stored points, but one actually belongs to the sibling.
    phot["flux_fluxcal"][0] *= -1
    with pytest.raises(ValueError):
        recover_ids(LID, OID, phot, loc, rows)


@pytest.mark.parametrize("sibling", [True, False])
def test_rejects_ambiguous_four_decimal_storage_even_with_distinct_raw_flux(sibling):
    rows = [point(S1, 100.0), point(S2, 100.000001, oid=OTHER if sibling else OID)]
    phot = legacy(rows[:1] if sibling else rows)
    with pytest.raises(ValueError):
        recover_ids(LID, OID, phot, locus(rows, (OID, OTHER) if sibling else (OID,)), rows)


@pytest.mark.parametrize("flag", ["glint_trail", "pixelFlags_offimage", "pixelFlags_saturated"])
def test_artifact_cuts_must_match_the_stored_observations(history, flag):
    phot, loc, rows = history
    rows[1]["properties"]["lsst_diaSource_" + flag] = True
    assert recover_ids(LID, OID, legacy(rows[:1]), loc, rows)["dia_source_id"] == [S1]
    with pytest.raises(ValueError):
        recover_ids(LID, OID, phot, loc, rows)


@pytest.mark.parametrize("field,value", [
    ("flux_fluxcal", 7095.2900390625), ("flux_fluxcal", math.nan), ("flux_fluxcal", True),
    ("flux_err_fluxcal", 0), ("flux_err_fluxcal", math.inf), ("flux_err_fluxcal", 3.0),
    ("band", "g"), ("mjd", math.nextafter(MJD, math.inf)), ("detected", 1), ("detected", False),
    ("point_dia_object_id", OTHER), ("dia_source_id", S2), ("dia_source_id", float(S1)),
])
def test_disagreement_in_any_stored_column_aborts_without_mutation(history, field, value):
    phot, loc, rows = history
    phot.setdefault(field, [None, None])[0] = value
    before = deepcopy(phot)
    with pytest.raises(ValueError):
        recover_ids(LID, OID, phot, loc, rows)
    assert phot == before


@pytest.mark.parametrize("field,value", [
    ("diaSourceId", float(S1)), ("diaSourceId", S2), ("diaSourceId", True),
    ("diaObjectId", float(OID)), ("diaObjectId", OTHER), ("diaObjectId", "0" + OID),
    ("midpointMjdTai", math.nextafter(MJD, math.inf)), ("psfFlux", True),
    ("psfFluxErr", math.nan), ("pixelFlags_saturated", "unknown"),
])
def test_rejects_invalid_explicit_source_data(history, field, value):
    phot, loc, rows = history
    rows[0]["properties"]["lsst_diaSource_" + field] = value
    with pytest.raises(ValueError):
        recover_ids(LID, OID, phot, loc, rows)


@pytest.mark.parametrize("problem", [
    "locus", "missing_id", "missing_time", "missing_band", "conflicting_object", "missing_alert",
    "duplicate_source", "duplicate_legacy", "longer_live_curve", "wrong_oid", "wrong_latest",
    "wrong_count", "misaligned", "misaligned_ids", "malformed", "empty", "missing_member",
])
def test_partial_or_inconsistent_history_is_rejected_as_a_unit(history, problem):
    phot, loc, rows = history
    p = rows[0]["properties"]
    props = loc["internal_properties"]
    if problem == "locus":
        loc["id"] += "x"
    elif problem == "missing_id":
        del p["lsst_diaSource_diaSourceId"]  # The lsst: suffix alone is insufficient.
    elif problem == "missing_time":
        p["ant_mjd"] = p.pop("lsst_diaSource_midpointMjdTai")
    elif problem == "missing_band":
        p["ant_passband"] = p.pop("lsst_diaSource_band")
    elif problem == "conflicting_object":
        p["lsst_diaObject_diaObjectId"] = OTHER
    elif problem == "missing_alert":
        rows.pop()
    elif problem == "duplicate_source":
        rows[0]["id"] = rows[1]["id"]
        p["lsst_diaSource_diaSourceId"] = S2
    elif problem == "duplicate_legacy":
        phot = {k: [v[0], v[0]] for k, v in phot.items()}
    elif problem == "longer_live_curve":
        phot = legacy(rows[:1])
    elif problem == "wrong_oid":
        props["survey"]["lsst"]["dia_object_id"] = [OTHER]
    elif problem == "wrong_latest":
        props["newest_alert_observation_time"] += 0.000001
    elif problem == "wrong_count":
        props["num_alerts"] += 1
    elif problem == "misaligned":
        phot["flux_fluxcal"].pop()
    elif problem == "misaligned_ids":
        phot["dia_source_id"] = [S1]
    elif problem == "malformed":
        rows[0]["properties"] = None
    elif problem == "empty":
        phot = {}
    elif problem == "missing_member":
        props["survey"]["lsst"]["dia_object_id"].append(OTHER)
    with pytest.raises(ValueError):
        recover_ids(LID, OID, phot, loc, rows)
