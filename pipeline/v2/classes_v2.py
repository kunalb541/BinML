"""10-Class Galactic Bulge stellar variability & microlensing taxonomy for BinML v2."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

CLASS_NAMES_V2: List[str] = [
    "Flat",             # 0: Quiescent / below SNR detectability
    "PSPL",             # 1: Single-lens microlensing (tE >= 1.5 d, incl. finite-source)
    "FFP",              # 2: Free-floating planet / sub-day ESPL microlensing (0.05 <= tE < 1.5 d)
    "NonPSPL",          # 3: Binary / bound-planet caustic microlensing
    "Transit",          # 4: Exoplanet transits (Mandel-Agol, SNR-conditioned down to ~3 mmag)
    "EclipsingBinary",  # 5: Detached / semi-detached / contact eclipsing binaries
    "Pulsator",         # 6: RR Lyrae, Cepheids, delta Scuti, rotational spot variables
    "LongPeriodVar",    # 7: Miras, semiregulars, OSARGs
    "Eruptive",         # 8: Dwarf novae, cataclysmic variables, Be outbursts
    "StellarFlare",     # 9: Impulsive blue-peaked M-dwarf flares (Davenport / Mendoza)
]

CLASS_TO_IDX_V2: Dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES_V2)}
N_CLASSES_V2: int = len(CLASS_NAMES_V2)

# 9-channel BinMLv6 binning constants (kept here so CPU shard workers need zero PyTorch!)
BAND_BINS_V6: Dict[str, int] = {"F146": 1024, "F087": 96, "F213": 96}
IN_CH_V6: int = 9


@dataclass(frozen=True)
class DetectabilityRuleV2:
    """SNR-conditioned observability cuts for BinML v2.

    Unlike v1's blanket 0.02-mag amplitude floor (which silently relabelled every Warm Neptune
    and super-Earth transit as Flat), BinML v2 splits detectability by coherent signal physics:
      * Periodic transits fold across N_tr transits -> detectable when dchi2_event >= 100 and
        depth >= 0.0025 mag (2.5x Roman's 1 mmag systematic floor).
      * Impulsive flares / sub-day FFPs peak over hours -> detectable when dchi2_event >= 80
        and peak amplitude >= 0.015 mag.
      * Standard microlensing / variables keep dchi2_event >= 250 and amplitude >= 0.015 mag.
    """
    dchi2_event_std: float = 250.0
    dchi2_transit: float = 180.0
    dchi2_impulsive: float = 80.0
    dchi2_anomaly: float = 160.0
    min_amp_std: float = 0.015
    min_amp_transit: float = 0.0030
    min_amp_anomaly: float = 0.015


# Balanced sampling fractions for AWS Spot shard generation (reweighted to real bulge priors at eval)
DEFAULT_SHARD_MIX_V2: Dict[str, float] = {
    "Flat": 0.14,
    "PSPL": 0.13,
    "FFP": 0.09,
    "NonPSPL": 0.15,
    "Transit": 0.12,
    "EclipsingBinary": 0.08,
    "Pulsator": 0.08,
    "LongPeriodVar": 0.07,
    "Eruptive": 0.07,
    "StellarFlare": 0.07,
}


def label_of_v2(name: str) -> int:
    return CLASS_TO_IDX_V2[name]
