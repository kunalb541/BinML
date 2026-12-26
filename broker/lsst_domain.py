"""Read-only reviews of the Rubin class taxonomy, never a new distance estimate."""
from __future__ import annotations

import math

# Canonical Galactic vs Extragalactic split (covers both BinML-LSST v2 20-class and v1 14-class)
LSST_GALACTIC_CLASSES: tuple[str, ...] = (
    "M-dwarf",
    "Dwarf-Nova",
    "uLens-Single",
    "uLens-Binary",
    "muLens-Single",
    "Cepheid",
    "RRL",
    "Delta-Scuti",
    "EB",
    "Mira",
)
LSST_EXTRAGALACTIC_CLASSES: tuple[str, ...] = (
    "SNIa",
    "SNIa-91bg",
    "SNIax",
    "SNIbc",
    "SNII",
    "KN",
    "SLSN-I",
    "TDE",
    "ILOT",
    "CART",
    "PISN",
    "AGN",
)


def domain(label):
    if label in LSST_GALACTIC_CLASSES:
        return "galactic"
    if label in LSST_EXTRAGALACTIC_CLASSES:
        return "extragalactic"
    return None


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _nearby(ev, payload):
    """Use only a current, unambiguous positional match. Never infer from a name alone."""
    epoch = ev.get("latest_mjd")
    if not isinstance(payload, dict) or not _number(epoch) or ev.get("enriched_mjd") != epoch:
        return []
    oid = ev.get("dia_object_id")
    if not oid or payload.get("dia_object_id") != oid:
        return []
    for key, low, high in (("ra_deg", 0, 360), ("dec_deg", -90, 90)):
        v = ev.get(key)
        if not _number(v) or not low <= v <= high or payload.get(key) != v:
            return []
    if any(payload.get(k, epoch) != epoch for k in ("enriched_mjd", "latest_mjd")):
        return []
    matches = payload.get("matches")
    if not isinstance(matches, list) or not all(isinstance(m, dict) for m in matches):
        return []
    hints = []
    for source in ("VSX", "SIMBAD", "GAIA_DR3"):
        candidates = [m for m in matches if m.get("catalog") == source]
        if len(candidates) != 1:
            continue
        m = candidates[0]
        sep, raw = m.get("sep_arcsec"), m.get("raw")
        if (m.get("status") != "ok" or m.get("matched") is not True
                or not isinstance(raw, dict) or type(raw.get("n_within_radius")) is not int
                or raw["n_within_radius"] != 1 or not _number(sep) or not 0 <= sep <= 1):
            continue
        kind = str(m.get("otype") or "").strip()
        hint = dict(catalog=source, sep_arcsec=sep, post_score=m.get("post_score") is True)
        if source == "GAIA_DR3":
            # Review thresholds only. A foreground star can overlap a true transient.
            p, sn, pm, ruwe = (m.get(k) for k in ("parallax_mas", "plx_snr", "pm", "ruwe"))
            if not (kind == "Star" and sep <= .5 and all(_number(v) for v in (p, sn, pm, ruwe))
                    and p > 0 and sn >= 10 and pm >= 5 and 0 < ruwe <= 1.4):
                continue
            hint.update(domain="galactic", parallax_mas=p, plx_snr=sn, pm=pm, ruwe=ruwe)
        else:
            column = "vsx_type" if source == "VSX" else "simbad_otype"
            if kind != ev.get(column):
                continue
            if source == "VSX":
                if kind in ("RRAB", "RRC", "RRD", "RRL"):
                    expected = "RRL"
                elif kind in ("UG", "UGSS", "UGSU", "UGZ"):
                    expected = "Dwarf-Nova"
                elif kind in ("E", "EA", "EB", "EW") and _number(m.get("period_days")) and 0 < m["period_days"] <= 1:
                    expected = "EB"
                else:
                    continue
            else:
                expected = {"RR*": "RRL", "EB*": "EB", "QSO": "AGN", "AGN": "AGN",
                            "Sy1": "AGN", "Sy2": "AGN"}.get(kind)
                if not expected:
                    continue
            hint.update(expected_class=expected, domain=domain(expected))
        hints.append(dict(hint, catalog_type=kind))
    return hints


def domain_scores(ev, *, balanced=False):
    """Summed model scores by class family, respecting the public deferrals."""
    label = ev.get("top_class_plasticc" if balanced else "top_class")
    leader = domain(label)
    n = ev.get("n_valid_obs")
    latest, enriched = ev.get("latest_mjd"), ev.get("enriched_mjd")
    if (not leader or not _number(n) or n < 4 or ev.get("suppress_probabilities")
            or (latest is not None and enriched is not None and enriched < latest)):
        return None
    out = dict(leader=leader, galactic=None, extragalactic=None, split=None)
    scores = ev.get("probabilities_plasticc" if balanced else "probabilities")
    if not isinstance(scores, dict) or not scores:
        return out
    if any(not domain(k) or not _number(v) or not 0 <= v <= 1 for k, v in scores.items()):
        return out
    total = math.fsum(scores.values())
    # The stored vectors have five decimal places per class.
    if abs(total - 1) > .00011 or label not in scores or scores[label] < max(scores.values()):
        return out
    g = math.fsum(v for k, v in scores.items() if k in LSST_GALACTIC_CLASSES) / total
    # Treat a tie within storage precision as unresolved.
    out.update(galactic=round(g, 6), extragalactic=round(1 - g, 6),
               split=(g if leader == "galactic" else 1 - g) <= .500055)
    return out


def domain_evidence(ev, payload=None):
    sky = domain_scores(ev)
    alt = domain_scores(ev, balanced=True)
    return dict(sky=sky, balanced=alt,
                prior_flip=bool(sky and alt and sky["leader"] != alt["leader"]),
                nearby=_nearby(ev, payload) if sky or alt else [])
