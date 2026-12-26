"""Independent reference labels for live Rubin objects.

The live classifier was developed on about 4,200 objects labelled from TNS, VSX, SIMBAD and
Milliquas. This module builds references from sources that did not exist or were not used then:
Gaia DR4 (2 December 2026) astrometry and variability classes, and SDSS spectra.

Every rule is explicit, conflicts are dropped instead of resolved, and each label records its source.
Four domains are used:

  static   a Milky Way star with no catalogued variability (what a moving or badly subtracted star is)
  variable a catalogued stellar variable
  agn      a quasar or active nucleus
  transient a spectroscopically typed supernova or tidal disruption event (TNS)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MATCH_ARCSEC = 0.7
PARALLAX_SIGMA = 5.0
MOTION_SIGMA = 6.0
QSO_PROB = 0.9

DR4_TO_CLASS = {
    "RR": "RRL", "ECL": "EB", "DSCT|SXPHE": "Delta-Scuti", "CEP": "Cepheid", "CV": "Dwarf-Nova", "AGN": "AGN",
}
# Catalogued variables that the live 20-class list has no name for.
DR4_OTHER_VARIABLE = ("SOLARLIKE", "LPV", "RS", "S", "YSO", "ELL", "BE|GCAS", "WD", "ACV", "SPB", "RCB", "SYST")
VSX_TO_CLASS = (
    (("RRAB", "RRC", "RRD", "RRL", "RR"), "RRL"),
    (("EA", "EB", "EW", "E", "EC", "ED", "ESD"), "EB"),
    (("DSCT", "HADS", "SXPHE", "DSCTC"), "Delta-Scuti"),
    (("UG", "UGSU", "UGSS", "UGZ", "UGWZ", "UGER", "CV", "AM", "NL"), "Dwarf-Nova"),
    (("DCEP", "CEP", "CW", "CWA", "CWB", "ACEP"), "Cepheid"),
)
TRANSIENT_FAMILIES = {
    "SNIa": ("SN IA", "SN IA-91T-LIKE", "SN IA-91BG-LIKE", "SN IA-PEC", "SN IA-CSM", "SN IA-SC", "SN IAX"),
    "SNII": ("SN II", "SN IIP", "SN IIL", "SN IIN", "SN II-P", "SN II-L"),
    "SNIbc": ("SN IB", "SN IC", "SN IB/C", "SN IC-BL", "SN IBN", "SN ICN", "SN IIB"),
    "SLSN": ("SLSN-I", "SLSN-II"),
    "TDE": ("TDE", "TDE-H", "TDE-HE", "TDE-H-HE"),
}
_FAMILY = {t: k for k, v in TRANSIENT_FAMILIES.items() for t in v}


def star_flag(gaia: pd.DataFrame) -> pd.Series:
    """Significant parallax or proper motion: the source is in the Milky Way."""
    plx = gaia.parallax / gaia.parallax_error
    pm = np.hypot(gaia.pmra / gaia.pmra_error, gaia.pmdec / gaia.pmdec_error)
    return (gaia.sep <= MATCH_ARCSEC) & ((plx > PARALLAX_SIGMA) | (pm > MOTION_SIGMA))


def vsx_class(v) -> str | None:
    """Map an unambiguous VSX type. Compound, uncertain and unlisted types return None."""
    s = str(v or "").strip().upper()
    if not s or any(c in s for c in "|:+"):
        return None
    head = s.split("/")[0]
    for types, name in VSX_TO_CLASS:
        if head in types:
            return name
    return None


def milliquas_agn(v) -> bool:
    """Spectroscopic Milliquas types only. Pure X-ray or radio associations are not accepted."""
    return str(v or "").strip()[:1] in ("Q", "A", "K", "N", "B")


def transient_family(t) -> str | None:
    return _FAMILY.get(" ".join(str(t or "").upper().split()))


def build_labels(objects: pd.DataFrame, gaia: pd.DataFrame, spectra: pd.Series | None = None) -> pd.DataFrame:
    """One row per object with `domain`, `cls`, `source`; unlabelled or conflicting objects have None.

    `objects` is indexed by Rubin object id with optional `tns_type`, `vsx_type`
    and `milliquas_type` columns.
    `gaia` is indexed the same way and holds the nearest DR4 match. `spectra` maps id to STAR/GALAXY/QSO.
    """
    ix = objects.index
    g = gaia.reindex(ix)
    star = star_flag(g).fillna(False).astype(bool)
    near = g.sep <= MATCH_ARCSEC
    dr4 = g.phot_variable_best_class.where(near)
    qso = near & (g.classprob_dsc_combmod_quasar > QSO_PROB)
    spec = (spectra.reindex(ix) if spectra is not None else pd.Series(None, index=ix, dtype=object))
    vsx = objects["vsx_type"].map(vsx_class) if "vsx_type" in objects else pd.Series(None, index=ix, dtype=object)
    tns = objects["tns_type"].map(transient_family) if "tns_type" in objects else pd.Series(None, index=ix, dtype=object)
    mq = objects["milliquas_type"].map(milliquas_agn).astype(bool) if "milliquas_type" in objects else pd.Series(False, index=ix)

    out = pd.DataFrame(index=ix, columns=["domain", "cls", "source"], dtype=object)

    def put(mask, domain, cls, source):
        mask = mask & out.domain.isna()
        out.loc[mask, "domain"] = domain
        out.loc[mask, "cls"] = cls[mask] if isinstance(cls, pd.Series) else cls
        out.loc[mask, "source"] = source

    put(tns.notna() & ~star, "transient", tns, "tns")
    put((spec == "QSO") & ~star, "agn", "AGN", "sdss")
    dcls = dr4.map(DR4_TO_CLASS)
    put((dcls == "AGN") & ~star, "agn", "AGN", "gaia_dr4_var")
    put(dcls.notna() & (dcls != "AGN") & ~qso & (spec != "QSO") & (spec != "GALAXY"), "variable", dcls, "gaia_dr4_var")
    put(dr4.isin(DR4_OTHER_VARIABLE) & ~qso & (spec != "QSO"), "variable", "other", "gaia_dr4_var")
    put(vsx.notna() & ~qso & (spec != "QSO") & (dcls != "AGN"), "variable", vsx, "vsx")
    put(mq & ~star & dr4.isna() & (spec != "STAR"), "agn", "AGN", "milliquas")
    put(qso & ~star & dr4.isna(), "agn", "AGN", "gaia_dr4_dsc")
    has_vsx = objects["vsx_type"].fillna("").astype(str).str.len() > 0 if "vsx_type" in objects else False
    put(star & dr4.isna() & ~has_vsx & ~qso & (spec != "GALAXY") & (spec != "QSO"), "static", "static", "gaia_dr4_astrometry")
    # conflicts between independent sources are removed, not decided
    clash = (vsx.notna() & dcls.notna() & (vsx != dcls)) | (star & (dcls == "AGN")) | (star & spec.isin(["QSO", "GALAXY"]))
    out.loc[clash, ["domain", "cls", "source"]] = None
    out = out.astype(object).where(out.notna(), None)
    out["conflict"] = clash
    out["star"] = star
    return out
