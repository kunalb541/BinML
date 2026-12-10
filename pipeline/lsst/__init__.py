"""Rubin Observatory / LSST 6-band (`ugrizy`) continuous-time extension of BinML (`BinML-LSST`).

Reuses BinML v2.2's core calibration & uncertainty stack (LogitNorm, temperature scaling,
128-D shrunk-covariance Mahalanobis OOD, Val-Cal Mondrian 95% conformal sets, and 3-seed
epistemic JSD) on a continuous-time multi-band Transformer designed specifically for irregular
multi-year Rubin/LSST difference-imaging alert streams (with negative fluxes, 6 optical
bands `ugrizy`, causal alert-prefix truncation, contextual metadata with photo-z dropout,
Galactic microlensing adapters, and ANTARES/Fink/LSST Science Pipelines live packet ingest).
"""
from __future__ import annotations

from pipeline.lsst.classes_lsst import (
    CLASS_NAMES_LSST,
    GALACTIC_CLASS_INDICES,
    LSST_BAND_TO_IDX,
    LSST_BAND_WAVELENGTH_NM,
    LSST_BANDS,
    N_BANDS_LSST,
    N_CLASSES_LSST,
    OOD_TARGET_NAMES,
    PLASTICC_ID_TO_IDX,
    PLASTICC_IDX_TO_ID,
    PLASTICC_WEIGHTS,
    SUPERCLASS_NAMES_LSST,
)

__all__ = [
    "CLASS_NAMES_LSST",
    "GALACTIC_CLASS_INDICES",
    "LSST_BANDS",
    "LSST_BAND_TO_IDX",
    "LSST_BAND_WAVELENGTH_NM",
    "N_BANDS_LSST",
    "N_CLASSES_LSST",
    "OOD_TARGET_NAMES",
    "PLASTICC_ID_TO_IDX",
    "PLASTICC_IDX_TO_ID",
    "PLASTICC_WEIGHTS",
    "SUPERCLASS_NAMES_LSST",
]
