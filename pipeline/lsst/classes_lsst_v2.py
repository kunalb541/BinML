"""Official 20-class modern Vera C. Rubin / LSST ELAsTiCC v2 taxonomy (`BinML-LSST v2`).

Exact 1-to-1 superset of the official LSST DESC ELAsTiCC v2 19-class taxonomy
(`elasticc2_gentypeofclassid.csv`), splitting `uLens` (`2235`) cleanly into:
  - `uLens-Single` (`gentype = 87, 88`: GenLens + PyLIMA)
  - `uLens-Binary` (`gentype = 89`: binary/planetary caustic microlensing)

Summing `P(uLens-Single) + P(uLens-Binary) = P(uLens)` recovers the exact official 19-class
ELAsTiCC v2 benchmark for apples-to-apples comparison with Fink, ALeRCE, ANTARES, and Astro-ORACLE,
while natively unlocking binary/planetary microlensing discovery in Rubin `ugrizy`!
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

# 20 leaf classes (ordered by official ELAsTiCC v2 taxonomy tree)
CLASS_NAMES_LSST_V2: Tuple[str, ...] = (
    # Level-2: SN-like (0..4)
    "SNIa",
    "SNIa-91bg",
    "SNIax",
    "SNIbc",
    "SNII",
    # Level-2: Fast (5..9)
    "KN",
    "M-dwarf",
    "Dwarf-Nova",
    "uLens-Single",
    "uLens-Binary",
    # Level-2: Long (10..14)
    "SLSN-I",
    "TDE",
    "ILOT",
    "CART",
    "PISN",
    # Level-2: Periodic (15..18)
    "Cepheid",
    "RRL",
    "Delta-Scuti",
    "EB",
    # Level-2: Non-Periodic (19)
    "AGN",
)
N_CLASSES_LSST_V2: int = len(CLASS_NAMES_LSST_V2)
CLASS_TO_IDX_V2: Dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES_LSST_V2)}

# Official 19-class ELAsTiCC v2 leaf names (merging uLens-Single + uLens-Binary -> uLens)
ELASTICC2_OFFICIAL19_NAMES: Tuple[str, ...] = (
    "SNIa", "SNIa-91bg", "SNIax", "SNIbc", "SNII",
    "KN", "M-dwarf", "Dwarf-Nova", "uLens",
    "SLSN-I", "TDE", "ILOT", "CART", "PISN",
    "Cepheid", "RRL", "Delta-Scuti", "EB", "AGN",
)
CLASS20_TO_OFFICIAL19: Tuple[int, ...] = (
    0, 1, 2, 3, 4,
    5, 6, 7, 8, 8,  # uLens-Single & uLens-Binary -> uLens (8)
    9, 10, 11, 12, 13,
    14, 15, 16, 17, 18,
)

# Level-2 Broad Hierarchy (5-way official ELAsTiCC v2 categories)
BROAD_NAMES_V2: Tuple[str, ...] = ("SN-like", "Fast", "Long", "Periodic", "AGN")
N_BROAD_V2: int = len(BROAD_NAMES_V2)
CLASS_TO_BROAD_V2: Tuple[int, ...] = (
    0, 0, 0, 0, 0,  # SN-like
    1, 1, 1, 1, 1,  # Fast
    2, 2, 2, 2, 2,  # Long
    3, 3, 3, 3,     # Periodic
    4,              # AGN (Non-Periodic Recurring)
)

# Level-1 Top Hierarchy (2-way official ELAsTiCC v2 split)
TOP_NAMES_V2: Tuple[str, ...] = ("Non-Recurring", "Recurring")
CLASS_TO_TOP_V2: Tuple[int, ...] = (
    0, 0, 0, 0, 0,  # SN-like -> Non-Recurring
    0, 0, 0, 0, 0,  # Fast -> Non-Recurring
    0, 0, 0, 0, 0,  # Long -> Non-Recurring
    1, 1, 1, 1,     # Periodic -> Recurring
    1,              # AGN -> Recurring
)

# Exact mapping from SNANA ELAsTiCC v2 `SIM_TYPE_INDEX` (gentype) -> 20-class index
ELASTICC2_GENTYPE_TO_IDX: Dict[int, int] = {
    10: CLASS_TO_IDX_V2["SNIa"],          # SNIa-SALT3
    11: CLASS_TO_IDX_V2["SNIa-91bg"],     # SNIa-91bg
    12: CLASS_TO_IDX_V2["SNIax"],         # SNIax
    20: CLASS_TO_IDX_V2["SNIbc"],         # SNIb-Templates
    21: CLASS_TO_IDX_V2["SNIbc"],         # SNIb+HostXT_V19
    25: CLASS_TO_IDX_V2["SNIbc"],         # SNIc-Templates
    26: CLASS_TO_IDX_V2["SNIbc"],         # SNIc+HostXT_V19
    27: CLASS_TO_IDX_V2["SNIbc"],         # SNIcBL+HostXT_V19
    30: CLASS_TO_IDX_V2["SNII"],          # SNII-NMF
    31: CLASS_TO_IDX_V2["SNII"],          # SNII-Templates
    32: CLASS_TO_IDX_V2["SNII"],          # SNII+HostXT_V19
    35: CLASS_TO_IDX_V2["SNII"],          # SNIIn-MOSFIT
    36: CLASS_TO_IDX_V2["SNII"],          # SNIIn+HostXT_V19
    37: CLASS_TO_IDX_V2["SNII"],          # SNIIb+HostXT_V19
    40: CLASS_TO_IDX_V2["SLSN-I"],        # SLSN-I+host / no_host
    42: CLASS_TO_IDX_V2["TDE"],           # TDE
    45: CLASS_TO_IDX_V2["ILOT"],          # ILOT
    46: CLASS_TO_IDX_V2["CART"],          # CART
    50: CLASS_TO_IDX_V2["KN"],            # KN_K17
    51: CLASS_TO_IDX_V2["KN"],            # KN_B19
    59: CLASS_TO_IDX_V2["PISN"],          # PISN
    60: CLASS_TO_IDX_V2["AGN"],           # CLAGN
    80: CLASS_TO_IDX_V2["RRL"],           # RR Lyrae
    82: CLASS_TO_IDX_V2["M-dwarf"],       # M-dwarf flare
    83: CLASS_TO_IDX_V2["EB"],            # Eclipsing Binary
    84: CLASS_TO_IDX_V2["Dwarf-Nova"],    # Dwarf Nova (CV)
    87: CLASS_TO_IDX_V2["uLens-Single"],  # uLens-Single_PyLIMA
    88: CLASS_TO_IDX_V2["uLens-Single"],  # uLens-Single-GenLens
    89: CLASS_TO_IDX_V2["uLens-Binary"],  # uLens-Binary
    90: CLASS_TO_IDX_V2["Cepheid"],       # Cepheid
    91: CLASS_TO_IDX_V2["Delta-Scuti"],   # Delta Scuti
}

# Fallback mapping from directory prefix (for verification against SIM_TYPE_INDEX)
ELASTICC2_DIR_TO_IDX: Dict[str, int] = {
    "ELASTICC2_TRAIN_02_SNIa-SALT3": CLASS_TO_IDX_V2["SNIa"],
    "ELASTICC2_TRAIN_02_SNIa-91bg": CLASS_TO_IDX_V2["SNIa-91bg"],
    "ELASTICC2_TRAIN_02_SNIax": CLASS_TO_IDX_V2["SNIax"],
    "ELASTICC2_TRAIN_02_SNIb+HostXT_V19": CLASS_TO_IDX_V2["SNIbc"],
    "ELASTICC2_TRAIN_02_SNIb-Templates": CLASS_TO_IDX_V2["SNIbc"],
    "ELASTICC2_TRAIN_02_SNIc+HostXT_V19": CLASS_TO_IDX_V2["SNIbc"],
    "ELASTICC2_TRAIN_02_SNIc-Templates": CLASS_TO_IDX_V2["SNIbc"],
    "ELASTICC2_TRAIN_02_SNIcBL+HostXT_V19": CLASS_TO_IDX_V2["SNIbc"],
    "ELASTICC2_TRAIN_02_SNII+HostXT_V19": CLASS_TO_IDX_V2["SNII"],
    "ELASTICC2_TRAIN_02_SNII-NMF": CLASS_TO_IDX_V2["SNII"],
    "ELASTICC2_TRAIN_02_SNII-Templates": CLASS_TO_IDX_V2["SNII"],
    "ELASTICC2_TRAIN_02_SNIIb+HostXT_V19": CLASS_TO_IDX_V2["SNII"],
    "ELASTICC2_TRAIN_02_SNIIn+HostXT_V19": CLASS_TO_IDX_V2["SNII"],
    "ELASTICC2_TRAIN_02_SNIIn-MOSFIT": CLASS_TO_IDX_V2["SNII"],
    "ELASTICC2_TRAIN_02_KN_K17": CLASS_TO_IDX_V2["KN"],
    "ELASTICC2_TRAIN_02_KN_B19": CLASS_TO_IDX_V2["KN"],
    "ELASTICC2_TRAIN_02_Mdwarf-flare": CLASS_TO_IDX_V2["M-dwarf"],
    "ELASTICC2_TRAIN_02_dwarf-nova": CLASS_TO_IDX_V2["Dwarf-Nova"],
    "ELASTICC2_TRAIN_02_uLens-Single-GenLens": CLASS_TO_IDX_V2["uLens-Single"],
    "ELASTICC2_TRAIN_02_uLens-Single_PyLIMA": CLASS_TO_IDX_V2["uLens-Single"],
    "ELASTICC2_TRAIN_02_uLens-Binary": CLASS_TO_IDX_V2["uLens-Binary"],
    "ELASTICC2_TRAIN_02_SLSN-I+host": CLASS_TO_IDX_V2["SLSN-I"],
    "ELASTICC2_TRAIN_02_SLSN-I_no_host": CLASS_TO_IDX_V2["SLSN-I"],
    "ELASTICC2_TRAIN_02_TDE": CLASS_TO_IDX_V2["TDE"],
    "ELASTICC2_TRAIN_02_ILOT": CLASS_TO_IDX_V2["ILOT"],
    "ELASTICC2_TRAIN_02_CART": CLASS_TO_IDX_V2["CART"],
    "ELASTICC2_TRAIN_02_PISN": CLASS_TO_IDX_V2["PISN"],
    "ELASTICC2_TRAIN_02_Cepheid": CLASS_TO_IDX_V2["Cepheid"],
    "ELASTICC2_TRAIN_02_RRL": CLASS_TO_IDX_V2["RRL"],
    "ELASTICC2_TRAIN_02_d-Sct": CLASS_TO_IDX_V2["Delta-Scuti"],
    "ELASTICC2_TRAIN_02_EB": CLASS_TO_IDX_V2["EB"],
    "ELASTICC2_TRAIN_02_CLAGN": CLASS_TO_IDX_V2["AGN"],
}

# Cross-simulator mapping from PLAsTiCC target ID -> ELAsTiCC v2 20-class index
# (Note: PLAsTiCC Mira=53 is STRICTLY UNSEEN in ELAsTiCC v2 -> ideal zero-shot OOD benchmark!)
PLASTICC_TO_V2_IDX: Dict[int, Optional[int]] = {
    6: CLASS_TO_IDX_V2["uLens-Single"],
    15: CLASS_TO_IDX_V2["TDE"],
    16: CLASS_TO_IDX_V2["EB"],
    42: CLASS_TO_IDX_V2["SNII"],
    52: CLASS_TO_IDX_V2["SNIax"],
    53: None,  # Mira: strictly unseen OOD!
    62: CLASS_TO_IDX_V2["SNIbc"],
    64: CLASS_TO_IDX_V2["KN"],
    65: CLASS_TO_IDX_V2["M-dwarf"],
    67: CLASS_TO_IDX_V2["SNIa-91bg"],
    88: CLASS_TO_IDX_V2["AGN"],
    90: CLASS_TO_IDX_V2["SNIa"],
    92: CLASS_TO_IDX_V2["RRL"],
    95: CLASS_TO_IDX_V2["SLSN-I"],
    991: CLASS_TO_IDX_V2["uLens-Binary"],
    992: CLASS_TO_IDX_V2["ILOT"],
    993: CLASS_TO_IDX_V2["CART"],
    994: CLASS_TO_IDX_V2["PISN"],
}


def merge_probs_20_to_official19(probs_20: np.ndarray) -> np.ndarray:
    """Exact probability marginalization from 20-class (`uLens-Single` + `uLens-Binary`) to 19-class ELAsTiCC v2."""
    p = np.asarray(probs_20, dtype=np.float64)
    out = np.zeros((*p.shape[:-1], len(ELASTICC2_OFFICIAL19_NAMES)), dtype=np.float64)
    for c20, c19 in enumerate(CLASS20_TO_OFFICIAL19):
        out[..., c19] += p[..., c20]
    return out


def merge_probs_20_to_broad5(probs_20: np.ndarray) -> np.ndarray:
    """Exact marginalization from 20 leaf classes -> 5-way ELAsTiCC v2 broad categories."""
    p = np.asarray(probs_20, dtype=np.float64)
    out = np.zeros((*p.shape[:-1], N_BROAD_V2), dtype=np.float64)
    for c20, b5 in enumerate(CLASS_TO_BROAD_V2):
        out[..., b5] += p[..., c20]
    return out


def merge_probs_20_to_top2(probs_20: np.ndarray) -> np.ndarray:
    """Exact marginalization from 20 leaf classes -> 2-way (Non-Recurring vs Recurring)."""
    p = np.asarray(probs_20, dtype=np.float64)
    out = np.zeros((*p.shape[:-1], 2), dtype=np.float64)
    for c20, t2 in enumerate(CLASS_TO_TOP_V2):
        out[..., t2] += p[..., c20]
    return out


def broad5_prob_dict(probs_20: np.ndarray) -> Dict[str, float]:
    b5 = merge_probs_20_to_broad5(np.asarray(probs_20, dtype=np.float64))
    return {BROAD_NAMES_V2[i]: round(float(b5[i]), 5) for i in range(N_BROAD_V2)}


def top2_prob_dict(probs_20: np.ndarray) -> Dict[str, float]:
    t2 = merge_probs_20_to_top2(np.asarray(probs_20, dtype=np.float64))
    return {TOP_NAMES_V2[i]: round(float(t2[i]), 5) for i in range(2)}
