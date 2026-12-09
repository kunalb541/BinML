"""BinML v2 — 10-Class Audited Galactic Bulge Time-Domain Pipeline (AWS Credits Sprint).

Extends BinML v1 (6 classes, 15-min legacy cadence, error-agnostic 5-ch bins) to:
  * 10 Galactic Bulge stellar & exoplanet classes (adding FFP, Transit, EclipsingBinary, StellarFlare)
  * Native 12.1-min / 66-s ROMAN_BANDS_AUDITED photometry with filter-wheel F146 displacement
  * Non-grey bulge SEDs, crowded-field bkg_mult ~ LogU(0.5, 10), m_base up to 26.5 AB
  * 9-channel uncertainty-aware binning (dm_mean/min/max, frac, mask, z_mean/min/max, intra_chi2)
  * BinMLv6 architecture (1024->256 F146 tokens, 4 extrema carry lanes, LogitNorm, prior-season tokens)
  * Temperature + Prior-Bias calibration, Mahalanobis OOD, and Mondrian Split Conformal sets
"""
from .classes_v2 import CLASS_NAMES_V2, CLASS_TO_IDX_V2, N_CLASSES_V2, label_of_v2
from .model_v2 import BAND_BINS_V6, IN_CH_V6, BinMLv6, ModelConfigV6

__all__ = [
    "CLASS_NAMES_V2",
    "CLASS_TO_IDX_V2",
    "N_CLASSES_V2",
    "label_of_v2",
    "BAND_BINS_V6",
    "IN_CH_V6",
    "ModelConfigV6",
    "BinMLv6",
]
