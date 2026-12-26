"""One physics step on top of the live 20-class score.

The live model has no class for an alert that is only a subtraction residual: a star that moved since
the template was taken, or the core of a bright galaxy. It files those objects under supernova, AGN or
variable. It also learned that a known host redshift means AGN, because its labelled AGN were found
through host catalogues. This stage takes the score as the site stores it and

  1. adds two outputs, "Residual" and "Other star" (a real stellar variable outside the 20 classes),
  2. splits AGN from transients with alert physics and the live score together,
  3. re-ranks AGN and the four variable classes that have enough independent labels.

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

LIVE = ("SNIa", "SNIa-91bg", "SNIax", "SNIbc", "SNII", "KN", "M-dwarf", "Dwarf-Nova", "uLens-Single", "uLens-Binary",
        "SLSN-I", "TDE", "ILOT", "CART", "PISN", "Cepheid", "RRL", "Delta-Scuti", "EB", "AGN")
OUT = LIVE + ("Other star", "Residual")
TRANSIENT = ("SNIa", "SNIa-91bg", "SNIax", "SNIbc", "SNII", "KN", "SLSN-I", "TDE", "ILOT", "CART", "PISN")
RANKED = ("AGN", "RRL", "EB", "Delta-Scuti", "Dwarf-Nova")
RANK_LABELS = RANKED + ("other",)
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
GAIA = ("g_mag", "g_col", "g_plx", "g_pm", "g_quasar", "g_galaxy", "g_abs")


def gaia_features(gaia: pd.DataFrame, radius: float = 0.7) -> pd.DataFrame:
    """Astrometry and colour of the nearest Gaia source, blank beyond `radius` arcsec."""
    near = gaia.sep <= radius
    plx = gaia.parallax / gaia.parallax_error
    with np.errstate(divide="ignore", invalid="ignore"):
        absolute = gaia.phot_g_mean_mag + 5 * np.log10(gaia.parallax.where(gaia.parallax > 0)) - 10
    return pd.DataFrame({
        "g_mag": gaia.phot_g_mean_mag, "g_col": gaia.bp_rp, "g_plx": plx,
        "g_pm": np.hypot(gaia.pmra / gaia.pmra_error, gaia.pmdec / gaia.pmdec_error),
        "g_quasar": gaia.classprob_dsc_combmod_quasar, "g_galaxy": gaia.classprob_dsc_combmod_galaxy,
        "g_abs": absolute.where(plx > 3),
    }).where(near)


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


def decide(p: np.ndarray) -> np.ndarray:
    """Called class. Transients compete as one family first: eleven names must not split their own vote."""
    p = np.asarray(p, dtype=float)
    family = p[:, _T].sum(1)
    rest = p.copy()
    rest[:, _T] = 0.0
    best = np.where(family >= rest.max(1), _T[p[:, _T].argmax(1)], rest.argmax(1))
    return np.array(OUT, dtype=object)[best]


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


# ---------- learned parts ----------

BINARY = dict(objective="binary", learning_rate=0.06, num_leaves=12, min_data_in_leaf=25, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, deterministic=True, force_row_wise=True)
MULTI = {**BINARY, "objective": "multiclass", "num_class": len(RANK_LABELS)}


def fit_static(x: pd.DataFrame, is_static: np.ndarray, weight: np.ndarray, trees: int = 120, seed: int = 1, threads: int = 2):
    import lightgbm as lgb
    return lgb.train({**BINARY, "seed": seed, "num_threads": threads}, lgb.Dataset(x, np.asarray(is_static, int), weight=weight), trees)


def fit_rank(x: pd.DataFrame, y: np.ndarray, trees: int = 90, seed: int = 1, threads: int = 2):
    """Square-root class weights: rare classes matter, but five labels must not outweigh a thousand."""
    import lightgbm as lgb
    n = np.bincount(y, minlength=len(RANK_LABELS))
    w = np.sqrt(n.max() / np.maximum(n, 1))
    return lgb.train({**MULTI, "seed": seed, "num_threads": threads}, lgb.Dataset(x, y, weight=w[y]), trees)


def fit_agn(x: pd.DataFrame, is_agn: np.ndarray, weight: np.ndarray, trees: int = 150, seed: int = 1, threads: int = 2):
    import lightgbm as lgb
    par = {**BINARY, "learning_rate": 0.05, "num_leaves": 10, "seed": seed, "num_threads": threads}
    return lgb.train(par, lgb.Dataset(x, np.asarray(is_agn, int), weight=weight), trees)


def agn_weights(is_agn: np.ndarray, faint: np.ndarray, typed: np.ndarray) -> np.ndarray:
    """AGN and transients count equally. So do AGN with and without a Gaia match. Typed transients get 30% of their side."""
    is_agn, faint, typed = (np.asarray(a, dtype=bool) for a in (is_agn, faint, typed))
    w = np.zeros(len(is_agn))
    for m, share in ((is_agn & faint, 0.5), (is_agn & ~faint, 0.5), (~is_agn & typed, 0.3), (~is_agn & ~typed, 0.7)):
        if m.any():
            w[m] = share / m.sum()
    return w / w.mean()


def fit_blend(physics: np.ndarray, live: np.ndarray, is_agn: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Two weights and an offset. `physics` must be out-of-fold, or its weight comes out too large."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=10.0).fit(np.column_stack([physics, live]), np.asarray(is_agn, int), sample_weight=weight)
    return np.r_[m.coef_[0], m.intercept_]


def blend(physics: np.ndarray, live: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Probability of AGN given "AGN or transient"."""
    return 1 / (1 + np.exp(-np.clip(coef[0] * np.asarray(physics) + coef[1] * np.asarray(live) + coef[2], -500, 500)))


def static_weights(domain: pd.Series, faint: pd.Series) -> np.ndarray:
    """Equal total weight for star residuals and everything else, with each other domain counted equally.

    Objects without a Gaia match are the ones this head has to decide alone, so within a domain they
    get the same total weight as the matched ones.
    """
    w = pd.Series(0.0, index=domain.index)
    s = domain == "static"
    w[s] = 0.5 / max(s.sum(), 1)
    rest = [d for d in domain[~s].unique()]
    for d in rest:
        parts = [m for m in ((domain == d) & faint, (domain == d) & ~faint) if m.sum() >= 25] or [domain == d]
        for m in parts:
            w[m] = 0.5 / len(rest) / len(parts) / m.sum()
    return (w / w[w > 0].mean()).to_numpy()
