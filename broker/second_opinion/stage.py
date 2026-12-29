"""One physics step on top of the live 20-class score.

The live model has no class for an alert that is only a subtraction residual: a star that moved since
the template was taken, or the core of a bright galaxy. It files those objects under supernova, AGN or
variable. It also learned that a known host redshift means AGN, because its labelled AGN were found
through host catalogues. This stage takes the score as the site stores it and

  1. adds two outputs, "Residual" and "Other star" (a real stellar variable outside the 20 classes),
  2. splits AGN from transients with alert physics and the live score together,
  3. re-ranks AGN and the four variable classes that have enough independent labels,
  4. takes over the type of a variable star that Gaia DR4 has already classified, never calls a sure Gaia quasar a residual, and
     never names a dwarf nova that would have to lie far outside the disc of the Milky Way.

Fixed by construction, not learned:

  - A Gaia star cannot be extragalactic, but it can still be any Galactic class, including microlensing.
  - Whether an object has a Gaia match, a host or a redshift is never given to the trees. Labels for
    variable stars and most AGN require a match while transients rarely have one, so a model given that
    fact would learn the label source instead of the sky. The live score still knows about the host.
  - The order of the transient classes among themselves is left to the live score.

The learned parts see difference photometry only, plus Gaia colour and astrometry for the ranking of
objects that do have a match.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import MICROLENSING, SUPERNOVA

LIVE = ("SNIa", "SNIa-91bg", "SNIax", "SNIbc", "SNII", "KN", "M-dwarf", "Dwarf-Nova", "uLens-Single", "uLens-Binary",
        "SLSN-I", "TDE", "ILOT", "CART", "PISN", "Cepheid", "RRL", "Delta-Scuti", "EB", "AGN")
OUT = LIVE + ("Other star", "Residual")
TRANSIENT = ("SNIa", "SNIa-91bg", "SNIax", "SNIbc", "SNII", "KN", "SLSN-I", "TDE", "ILOT", "CART", "PISN")
CATEGORY = {c: "Supernova" if c in SUPERNOVA else "Microlensing" if c in MICROLENSING else c for c in OUT}
CATEGORIES = tuple(dict.fromkeys(CATEGORY.values()))
RANKED = ("AGN", "RRL", "EB", "Delta-Scuti", "Dwarf-Nova")
RANK_LABELS = RANKED + ("other",)
# Star types of Gaia DR4 (`phot_variable_best_class`) that answer the question on their own. AGN is not one of them, because a
# supernova or a tidal disruption can happen in an active galaxy. Solar-like and other weak variability does not explain an alert.
LISTED = {"RR": "RRL", "ECL": "EB", "DSCT|SXPHE": "Delta-Scuti", "CEP": "Cepheid", "CV": "Dwarf-Nova"}
LISTED_SHARE = 0.95  # right for 1,076 of 1,097 such stars with a specific VSX type, see experimental/rubin_dr4/README.md
QUASAR = 0.9  # Gaia's quasar probability from which on the source is taken for one
OUTBURST_MV = 5.5  # absolute magnitude of the faintest dwarf novae in outburst, so distances from it are lower limits
DISC_KPC = 5.0  # five times the scale height of old cataclysmic variables
MATCH_ARCSEC = 0.7
PARALLAX_SIGMA = 5.0
MOTION_SIGMA = 6.0
OTHER, RESIDUAL = OUT.index("Other star"), OUT.index("Residual")

# Absolute brightness and cadence describe how a label was obtained at least as much as what the
# object is, and centroids are not in the broker's request. None of them is used.
EXCLUDED = ("tpl_r", "tpl_i", "peak_mag", "n", "n_nights", "n_bands", "span", "sig_span", "max_gap", "cen_rms", "cen_chi")
PHOTOMETRY = (
    "snr_med", "snr_max", "snr_min", "frac_pos", "frac_neg", "both_signs", "minor_sign", "episodes", "episodes_pos",
    "pos_span", "night_sign_changes", "rel_med", "rel_p10", "rel_max", "dipole", "ext_med", "chi2dof", "ap_psf", "size_ratio",
    "dif_sci", "dif_tpl", "tpl_g_r", "tpl_r_i", "tpl_i_z", "amp_mag", "dif_g_r", "dif_r_i", "sf_hour", "sf_day", "sf_10d",
    "sf_100d", "trend", "skew", "peak_frac", "half_width",
)
GAIA = ("g_mag", "g_col", "g_plx", "g_pm", "g_quasar", "g_galaxy", "g_abs", "g_scatter", "g_ruwe")


def gaia_features(gaia: pd.DataFrame, radius: float = MATCH_ARCSEC) -> pd.DataFrame:
    """Astrometry, colour and variability of the nearest Gaia source, blank beyond `radius` arcsec.

    `g_scatter` is how much the single Gaia measurements spread, relative to the mean flux (log10). RR Lyrae stars spread
    more than most eclipsing binaries."""
    near = gaia.sep <= radius
    plx = gaia.parallax / gaia.parallax_error
    with np.errstate(divide="ignore", invalid="ignore"):
        absolute = gaia.phot_g_mean_mag + 5 * np.log10(gaia.parallax.where(gaia.parallax > 0)) - 10
        scatter = np.log10(np.sqrt(gaia.phot_g_n_obs) / gaia.phot_g_mean_flux_over_error)
    return pd.DataFrame({
        "g_mag": gaia.phot_g_mean_mag, "g_col": gaia.bp_rp, "g_plx": plx,
        "g_pm": np.hypot(gaia.pmra / gaia.pmra_error, gaia.pmdec / gaia.pmdec_error),
        "g_quasar": gaia.classprob_dsc_combmod_quasar, "g_galaxy": gaia.classprob_dsc_combmod_galaxy,
        "g_abs": absolute.where(plx > 3),
        "g_scatter": scatter.where(np.isfinite(scatter)), "g_ruwe": gaia.ruwe,
    }).where(near)


def star_flag(gaia: pd.DataFrame) -> pd.Series:
    """Significant parallax or proper motion: the source is in the Milky Way."""
    plx = gaia.parallax / gaia.parallax_error
    pm = np.hypot(gaia.pmra / gaia.pmra_error, gaia.pmdec / gaia.pmdec_error)
    return (gaia.sep <= MATCH_ARCSEC) & ((plx > PARALLAX_SIGMA) | (pm > MOTION_SIGMA))


def live_matrix(probabilities: pd.Series) -> np.ndarray:
    """Live class vectors in `LIVE` order. Rows are NaN where the live model deferred ("Flat")."""
    rows = [[float(p[c]) if c in p else np.nan for c in LIVE] if isinstance(p, dict) and "Flat" not in p else [np.nan] * len(LIVE)
            for p in probabilities]
    m = np.asarray(rows, dtype=float).reshape(-1, len(LIVE))
    m = np.where(np.isfinite(m).any(1, keepdims=True), np.nan_to_num(m), np.nan)
    with np.errstate(invalid="ignore"):
        return m / m.sum(1, keepdims=True)


_T = np.array([LIVE.index(c) for c in TRANSIENT])
_R = np.array([LIVE.index(c) for c in RANKED])
_AGN = LIVE.index("AGN")
_C = np.array([CATEGORIES.index(CATEGORY[c]) for c in OUT])
_TC = np.isin(CATEGORIES, [CATEGORY[c] for c in TRANSIENT])  # the categories that are transients


def log_odds(live: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """AGN against all transients together, from the live score."""
    live = np.asarray(live, dtype=float)
    return np.log(live[:, _AGN] + floor) - np.log(live[:, _T].sum(1) + floor)


def combine(live: np.ndarray, static: np.ndarray, rank: np.ndarray, star: np.ndarray, agn: np.ndarray | None = None,
            floor: float = 1e-4) -> np.ndarray:
    """Final probabilities in `OUT` order.

    live    n x 20, normalised, no missing rows
    static  n, photometric probability that nothing really changed
    rank    n x 6 in `RANK_LABELS` order
    star    n, True when Gaia parallax or motion is significant
    agn     n, probability of AGN given "AGN or transient" (None keeps the live split)
    """
    live = np.asarray(live, dtype=float)
    static = np.clip(np.asarray(static, dtype=float), 0.0, 1.0)
    rank = np.asarray(rank, dtype=float)
    star = np.asarray(star, dtype=bool)
    p = live.copy()
    if agn is not None:
        both = p[:, _T].sum(1) + p[:, _AGN]
        q = np.clip(np.asarray(agn, dtype=float), 0.0, 1.0)
        p[:, _T] *= (both * (1 - q) / np.maximum(p[:, _T].sum(1), 1e-300))[:, None]
        p[:, _AGN] = both - p[:, _T].sum(1)
    # A star is not extragalactic. Its extragalactic mass becomes undecided Galactic mass.
    freed = np.where(star, p[:, _T].sum(1) + p[:, _AGN], 0.0)
    p[np.ix_(star, _T)] = 0.0
    p[star, _AGN] = 0.0
    r = rank.copy()
    r[star, 0] = 0.0
    r = np.clip(r, 0, None) + 1e-9
    r /= r.sum(1, keepdims=True)
    # Re-rank only the mass that already belongs to the ranked classes (plus freed mass).
    mass = p[:, _R].sum(1) + freed
    prior = p[:, _R] + floor
    prior[star, 0] = 0.0
    post = prior * r[:, :5]
    post /= np.maximum(post.sum(1, keepdims=True), 1e-300)
    other = r[:, 5]
    out = np.zeros((len(p), len(OUT)))
    out[:, :20] = p
    out[:, _R] = (mass * (1 - other))[:, None] * post
    out[:, OTHER] = mass * other
    out *= (1 - static)[:, None]
    out[:, RESIDUAL] = static
    return out / out.sum(1, keepdims=True)


def listed_type(gaia: pd.DataFrame) -> pd.Series:
    """The class that Gaia DR4 lists for a matched variable star, None for everything else."""
    near = gaia.sep <= MATCH_ARCSEC
    return pd.Series([LISTED.get(v) if ok else None for v, ok in zip(gaia["phot_variable_best_class"], near)], index=gaia.index, dtype=object)


def keep_quasars(p: np.ndarray, gaia: pd.DataFrame) -> np.ndarray:
    """A source that Gaia knows as a quasar is not an unchanged star. Its residual probability goes to AGN, transients keep theirs."""
    out = np.array(p, dtype=float)
    sure = ((gaia.sep <= MATCH_ARCSEC) & (gaia.classprob_dsc_combmod_quasar > QUASAR) & ~star_flag(gaia)).to_numpy(bool)
    out[sure, _AGN] += out[sure, RESIDUAL]
    out[sure, RESIDUAL] = 0.0
    return out


def disc_height(peak_mag, ra, dec) -> np.ndarray:
    """Least height in kpc above the Galactic plane of a dwarf nova in outburst at this brightness (degrees, J2000)."""
    ra, dec, pole = np.radians(ra), np.radians(dec), np.radians(27.12825)
    sin_b = np.sin(dec) * np.sin(pole) + np.cos(dec) * np.cos(pole) * np.cos(ra - np.radians(192.85948))
    return 10 ** ((np.asarray(peak_mag, dtype=float) - OUTBURST_MV + 5) / 5) / 1000 * np.abs(sin_b)


def drop_distant_novae(p: np.ndarray, gaia: pd.DataFrame, height) -> np.ndarray:
    """Dwarf novae belong to the disc. Without a Gaia match, one that would be too far above it is something else."""
    out = np.array(p, dtype=float)
    far = ~(gaia.sep <= MATCH_ARCSEC).to_numpy(bool) & (np.asarray(height, dtype=float) > DISC_KPC)
    out[far, OUT.index("Dwarf-Nova")] = 0.0
    out[far] /= out[far].sum(1, keepdims=True)
    return out


def use_listed(p: np.ndarray, listed) -> np.ndarray:
    """Give a listed star type `LISTED_SHARE` of the probability. The rest keeps its proportions."""
    out = np.array(p, dtype=float)
    for row, name in zip(out, listed):
        if name is not None:
            row *= 1 - LISTED_SHARE
            row[OUT.index(name)] += LISTED_SHARE
    return out


def by_category(p: np.ndarray) -> np.ndarray:
    """Probabilities in `CATEGORIES` order: the six supernova types are one category, single and binary lenses another."""
    p = np.asarray(p, dtype=float)
    return np.stack([p[:, _C == k].sum(1) for k in range(len(CATEGORIES))], axis=1)


def decide(p: np.ndarray) -> np.ndarray:
    """Called class: the likeliest type within the winning category.

    Names must not split their own vote. So all transients together compete with everything else first, and
    then the winning side's categories compete with each other.
    """
    p = np.asarray(p, dtype=float)
    group = by_category(p)
    transients_win = group[:, _TC].sum(1) >= group[:, ~_TC].max(1)
    winner = np.where(transients_win[:, None] == _TC, group, -1.0).argmax(1)
    return np.array(OUT, dtype=object)[np.where(_C == winner[:, None], p, -1.0).argmax(1)]


def confidence_set(p: np.ndarray, level: float = 0.95) -> list[str]:
    """Most likely answers until they hold `level` of the probability. All transients count as one answer."""
    p = np.asarray(p, dtype=float)
    answers = {"Transient": float(p[_T].sum()), **{c: float(p[i]) for i, c in enumerate(OUT) if c not in TRANSIENT}}
    out, total = [], 0.0
    for name, v in sorted(answers.items(), key=lambda kv: -kv[1]):
        out.append(name)
        total += v
        if total >= level:
            break
    return out


def blend(physics: np.ndarray, live: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Probability of AGN given "AGN or transient"."""
    return 1 / (1 + np.exp(-np.clip(coef[0] * np.asarray(physics) + coef[1] * np.asarray(live) + coef[2], -500, 500)))
