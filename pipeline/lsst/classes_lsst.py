"""Canonical Vera C. Rubin Observatory / LSST class taxonomy, passbands, and weights.

Follows the official PLAsTiCC unblinded taxonomy (Kessler et al. 2019, PASP 131, 094501;
Malz et al. 2019, AJ 158, 171):
  - 14 in-taxonomy astrophysical classes (5 Galactic + 9 Extragalactic)
  - Strictly held-out unseen Class-99 OOD anomaly classes (`991: muLens-Binary`,
    `992: ILOT`, `993: CaRT`, `994: PISN`, `995: muLens-String`) NEVER used in training
    or calibration, reserved exclusively for zero-shot OOD & epistemic JSD benchmarking.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

# 6 Rubin/LSST optical passbands (standard PLAsTiCC integer encoding 0..5)
LSST_BANDS: Tuple[str, ...] = ("u", "g", "r", "i", "z", "y")
N_BANDS_LSST: int = len(LSST_BANDS)
LSST_BAND_TO_IDX: Dict[str, int] = {b: i for i, b in enumerate(LSST_BANDS)}
# Effective central wavelengths in nm (LSST baseline throughput curves)
LSST_BAND_WAVELENGTH_NM: Tuple[float, ...] = (367.1, 482.7, 622.3, 754.6, 869.1, 971.2)

# 14 In-Taxonomy Classes (ordered: 0..4 Galactic, 5..13 Extragalactic)
CLASS_SPECS_LSST: Tuple[Tuple[int, str, str, float, int], ...] = (
    # (plasticc_id, canonical_name, realm, malz2019_weight, superclass_idx)
    (6, "muLens-Single", "galactic", 1.0, 0),
    (16, "EB", "galactic", 1.0, 1),
    (53, "Mira", "galactic", 1.0, 1),
    (65, "M-dwarf", "galactic", 1.0, 0),
    (92, "RRL", "galactic", 1.0, 1),
    (15, "TDE", "extragalactic", 1.0, 3),
    (42, "SNII", "extragalactic", 1.0, 2),
    (52, "SNIax", "extragalactic", 1.0, 2),
    (62, "SNIbc", "extragalactic", 1.0, 2),
    (64, "KN", "extragalactic", 2.0, 3),
    (67, "SNIa-91bg", "extragalactic", 1.0, 2),
    (88, "AGN", "extragalactic", 1.0, 3),
    (90, "SNIa", "extragalactic", 1.0, 2),
    (95, "SLSN-I", "extragalactic", 2.0, 3),
)

N_CLASSES_LSST: int = len(CLASS_SPECS_LSST)
CLASS_NAMES_LSST: Tuple[str, ...] = tuple(s[1] for s in CLASS_SPECS_LSST)
PLASTICC_IDX_TO_ID: Tuple[int, ...] = tuple(s[0] for s in CLASS_SPECS_LSST)
PLASTICC_ID_TO_IDX: Dict[int, int] = {s[0]: i for i, s in enumerate(CLASS_SPECS_LSST)}
CLASS_NAME_TO_IDX_LSST: Dict[str, int] = {s[1]: i for i, s in enumerate(CLASS_SPECS_LSST)}

# Aliases used in MultimodalUniverse/plasticc and ELAsTiCC v2
CLASS_ALIAS_TO_IDX_LSST: Dict[str, int] = {
    **CLASS_NAME_TO_IDX_LSST,
    "MicroLens-Single": 0,
    "muLens_Single": 0,
    "EclipsingBinary": 1,
    "LPV": 2,
    "M_dwarf": 3,
    "RR_Lyrae": 4,
    "RRLyrae": 4,
    "SNIa_91bg": 10,
    "SLSN": 13,
}

GALACTIC_CLASS_INDICES: Tuple[int, ...] = tuple(i for i, s in enumerate(CLASS_SPECS_LSST) if s[2] == "galactic")
EXTRAGALACTIC_CLASS_INDICES: Tuple[int, ...] = tuple(i for i, s in enumerate(CLASS_SPECS_LSST) if s[2] == "extragalactic")

# Official Malz et al. (2019) PLAsTiCC class weights (2.0 for KN & SLSN-I, 1.0 for others)
PLASTICC_WEIGHTS: np.ndarray = np.asarray([s[3] for s in CLASS_SPECS_LSST], dtype=np.float64)

SUPERCLASS_NAMES_LSST: Tuple[str, ...] = (
    "Galactic_Transient",   # 0: muLens-Single, M-dwarf
    "Galactic_Periodic",    # 1: EB, Mira, RRL
    "Extragalactic_SN",     # 2: SNII, SNIax, SNIbc, SNIa-91bg, SNIa
    "Extragalactic_Exotic", # 3: TDE, KN, AGN, SLSN-I
)
CLASS_TO_SUPERCLASS_LSST: Tuple[int, ...] = tuple(s[4] for s in CLASS_SPECS_LSST)

# Strictly held-out unseen Class-99 OOD anomaly classes (Kessler et al. 2019 Table 1)
OOD_TARGET_NAMES: Dict[int, str] = {
    991: "muLens-Binary",
    992: "ILOT",
    993: "CaRT",
    994: "PISN",
    995: "muLens-String",
    99: "Class99-Unknown",
}
OOD_TARGET_IDS: Tuple[int, ...] = tuple(sorted(OOD_TARGET_NAMES.keys()))

# Galactic Microlensing (Zenodo-ML/LSST-Light-Curves-Microlensing) class mapping
ZENODO_LSST_ML_CLASSES: Tuple[str, ...] = (
    "MicroLIA_ML",       # Single-lens point-source microlensing -> maps to muLens-Single (0)
    "Binary_ML",         # Binary-lens microlensing -> maps to unseen OOD 991 (muLens-Binary)
    "MicroLIA_RRLyrae",  # RR Lyrae -> maps to RRL (4)
    "Boson_Stars",       # Extended exotic dark-matter lens -> OOD
    "NFW",               # Extended NFW halo lens -> OOD
)
