"""Rubin domain checks do not route classifications or mutate scientific outputs."""
from copy import deepcopy

import numpy as np
import pytest

from broker.lsst_api import _preview_score
from broker.lsst_domain import domain, domain_evidence, domain_scores
from pipeline.lsst.classes_lsst import CLASS_SPECS_LSST
from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2


def row(**kwargs):
    return dict(dict(dia_object_id="313853499319255076", ra_deg=140., dec_deg=-55.,
                     enriched_mjd=61400., latest_mjd=61400., n_valid_obs=15,
                     top_class="AGN", top_prob=.4, probabilities={"AGN": .4, "RRL": .31, "EB": .29},
                     top_class_plasticc="RRL", probabilities_plasticc={"RRL": .9, "AGN": .1}), **kwargs)


def payload(**kwargs):
    return dict(dia_object_id="313853499319255076", ra_deg=140., dec_deg=-55.,
                matches=[dict(dict(catalog="GAIA_DR3", status="ok", matched=True,
                                   otype="Star", sep_arcsec=.138, raw={"n_within_radius": 1},
                                   parallax_mas=6.82, plx_snr=23.46, pm=14.7, ruwe=1.05), **kwargs)])


def test_taxonomies_and_prior_aware_class_totals():
    assert all(domain(name) == group for _, name, group, *_ in CLASS_SPECS_LSST)
    assert sum(domain(k) == "galactic" for k in CLASS_NAMES_LSST_V2) == 8
    assert sum(domain(k) == "extragalactic" for k in CLASS_NAMES_LSST_V2) == 12
    example = row()
    before = deepcopy(example)
    evidence = domain_evidence(example, payload())
    assert evidence["sky"] == dict(leader="extragalactic", galactic=.6, extragalactic=.4, split=True)
    assert evidence["balanced"] == dict(leader="galactic", galactic=.9, extragalactic=.1, split=False)
    assert evidence["prior_flip"] and evidence["nearby"][0]["plx_snr"] == 23.46
    assert example == before
    assert domain_scores(row(probabilities={"AGN": .50001, "RRL": .49998}))["split"]


@pytest.mark.parametrize("probs", [{"AGN": .9}, {"Flat": 1.}, {"AGN": 1.1, "RRL": -.1},
                                    {"AGN": .2, "EB": .8}, {"AGN": float("nan")}, {}, None])
def test_incomplete_and_invalid_scores_are_not_summed(probs):
    evidence = domain_scores(row(probabilities=probs))
    assert evidence["split"] is evidence["galactic"] is evidence["extragalactic"] is None


@pytest.mark.parametrize("changes", [dict(n_valid_obs=3), dict(latest_mjd=61401.),
                                      dict(top_class="Flat", top_class_plasticc="Flat")])
def test_deferrals_never_warn(changes):
    assert domain_evidence(row(**changes), payload()) == dict(sky=None, balanced=None, prior_flip=False, nearby=[])


@pytest.mark.parametrize("changes", [dict(sep_arcsec=-1), dict(sep_arcsec=.501), dict(otype="Galaxy"),
                                      dict(plx_snr=9.99), dict(parallax_mas=-1.), dict(pm=None),
                                      dict(ruwe=1.401), dict(status="error"), dict(matched=False),
                                      dict(raw={}), dict(raw={"n_within_radius": 2}), dict(raw=1)])
def test_gaia_review_requires_close_single_clean_star(changes):
    assert not domain_evidence(row(), payload(**changes))["nearby"]


def test_stale_ambiguous_or_wrong_catalog_rows_are_ignored():
    ev = row(vsx_type="UG")
    p = payload(catalog="VSX", otype="UG", post_score=True)
    hint = domain_evidence(ev, p)["nearby"][0]
    assert hint["domain"] == "galactic" and hint["expected_class"] == "Dwarf-Nova" and hint["post_score"]
    for bad in (dict(ra_deg=2), dict(enriched_mjd=61401), dict(dia_object_id="other"),
                dict(matches=p["matches"] * 2), dict(matches=[None])):
        assert not domain_evidence(ev, dict(p, **bad))["nearby"]
    assert not domain_evidence(row(vsx_type="UG:"), p)["nearby"]
    for kind in ("G", "*", "QSO?", "RR*?"):
        assert not domain_evidence(row(simbad_otype=kind), payload(catalog="SIMBAD", otype=kind))["nearby"]
    assert domain_evidence(row(vsx_type="E"), payload(catalog="VSX", otype="E", period_days=.4))["nearby"]
    assert not domain_evidence(row(vsx_type="E"), payload(catalog="VSX", otype="E", period_days=2))["nearby"]


def test_interactive_host_check_preserves_photometry_position_dust_and_original_prediction():
    class Scorer:
        is_v2 = True

        def __init__(self):
            self.calls = []

        def score_one(self, tok):
            self.calls.append(tok)
            return row() if tok["meta"][8] else row(top_class="EB", top_prob=.8, probabilities={"EB": .8, "AGN": .2})

    sc = Scorer()
    meta = np.arange(1, 16, dtype=float)
    tok = dict(meta=meta.copy(), obs_feats=np.ones((3, 4)))
    out = _preview_score(sc, tok)
    assert out["without_host"] == dict(deferred=False, top_class="EB", top_prob=.8, domain="galactic", domain_changed=True)
    assert out["top_class"] == "AGN" and len(sc.calls) == 2
    assert sc.calls[1]["obs_feats"] is tok["obs_feats"]
    np.testing.assert_array_equal(tok["meta"], meta)
    np.testing.assert_array_equal(sc.calls[1]["meta"], [0, 0, 0, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0])
    assert "without_host" not in _preview_score(sc, sc.calls[1])
    assert len(sc.calls) == 3
