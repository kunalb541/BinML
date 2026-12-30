"""Judge the stage on sky it has not seen: fit on four fifths of the sky cells, score the last fifth, repeat.

    F=experimental/rubin_dr4
    python -m experimental.rubin_dr4.evaluate --data DIR --out $F/results_v2.json --more STARS --model broker/second_opinion/stage.json.gz

DIR holds four tables with one row per object: `objects.parquet` (the site's stored answers), `labels.parquet`
(labels.build_labels), `features.parquet` (features.object_features) and `gaia.parquet` (nearest Gaia DR4 source).
--more names a folder with `labels`, `features` and `gaia` of further real variables (`real_stars_protocol.md`). None from the
sky that is being judged is used. With --model the stage is also fitted on all labels and saved. The run repeats everything with Gaia hidden from the
answers, because the reference labels of stars and of many AGN come from Gaia too.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from broker.second_opinion import score as A
from broker.second_opinion import stage as M
from broker.second_opinion.features import physics_flags
from experimental.rubin_dr4 import scorecard as S
from experimental.rubin_dr4.fit import fit

FOLDS = 5


def load(folder) -> dict:
    d = {k: pd.read_parquet(Path(folder) / f"{k}.parquet") for k in ("objects", "labels", "features", "gaia")}
    ix = d["objects"].index
    d.update({k: d[k].reindex(ix) for k in ("labels", "features", "gaia")})
    for c in ("probabilities", "conformal_set_95"):
        d["objects"][c] = d["objects"][c].map(json.loads)
    live = M.live_matrix(d["objects"].probabilities)
    d["live"] = np.where((d["features"]["n"] >= A.MIN_DETECTIONS).to_numpy()[:, None], live, np.nan)  # else the stage steps aside
    return d


def sky_folds(cell: pd.Series, k: int = FOLDS) -> np.ndarray:
    from sklearn.model_selection import GroupKFold
    fold = np.empty(len(cell), int)
    for i, (_, test) in enumerate(GroupKFold(k).split(cell, groups=cell)):
        fold[test] = i
    return fold


def held_out(x, gaia, labels, live, folds, k: int, threads: int = 2, blind: bool = False, more: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers and answers for fold `k`, from a stage that was fitted on the other folds only.
    With `blind` the answers are given as if Gaia had no match for any object."""
    known, scored = folds != k, np.flatnonzero((folds == k) & np.isfinite(live).all(1))
    if more is not None:
        away = ~more["labels"].cell.isin(set(labels.cell[~known]))
        more = {name: t[away] for name, t in more.items()}
    model = fit(x[known], gaia[known], labels[known], live[known], folds[known], threads=threads, more=more)
    seen = pd.DataFrame(np.nan, x.index[scored], A.GAIA_COLUMNS) if blind else gaia.iloc[scored]
    return scored, A.PhysicsStage(model).table(live[scored], x.iloc[scored], seen)


def load_more(folder) -> dict | None:
    if not folder:
        return None
    d = {k: pd.read_parquet(Path(folder) / f"{k}.parquet") for k in ("labels", "features", "gaia")}
    return {k: t.loc[d["labels"].index] for k, t in d.items()}


def _job(folder, blind, extra, k):
    d = load(folder)
    return held_out(d["features"], d["gaia"], d["labels"], d["live"], sky_folds(d["labels"].cell), k, blind=blind, more=load_more(extra))


def truth(labels: pd.DataFrame) -> pd.Series:
    """What a 95% set must contain. AGN and variable stars that were used to develop the live model do not count.
    Transients and unchanged stars count in any case."""
    t = labels.cls.where(labels.domain.isin(["agn", "variable"]) & ~labels.dev.astype(bool))
    return t.mask(t == "other", "Other star").mask(labels.domain == "static", "Residual").mask((labels.domain == "transient") | labels.weak_transient.astype(bool), "Transient")


def set_quality(sets: pd.Series, answer: pd.Series, cell: pd.Series) -> dict:
    """Mean size of all sets, and how often a set holds the truth where that is known. The eleven transient classes
    count as one answer on both sides, because the references cannot tell most of them apart."""
    short = sets[sets.map(bool)].map(lambda s: {"Transient" if c in M.TRANSIENT else c for c in s})
    known = answer.reindex(short.index).dropna()
    group = known.where(known.isin(["AGN", "Transient", "Residual", "Other star"]), "Variable star")
    hit = pd.Series([a in s for a, s in zip(known, short[known.index])], index=known.index)
    return {"mean_size": float(short.map(len).mean()),
            "holds_truth": {g: S.rate(hit[group == g], cell[known.index][group == g]) for g in sorted(group.unique())}}


def supernova_calls(top: pd.Series, labels: pd.DataFrame) -> dict:
    """Supernovae as one category: how many known ones are found, and what the calls with a known answer really are."""
    call, typed = top.isin(S.SUPERNOVA), labels.domain == "transient"
    weak = labels.weak_transient.astype(bool) & ~typed
    confirmed = typed & (labels.cls != "TDE")
    answer = labels.domain.mask(weak, "transient").map({"transient": "real transient", "agn": "AGN", "static": "unchanged star", "variable": "variable star"})
    known = call & answer.notna()
    return {"calls": int(call.sum()), "confirmed_supernovae_found": S.rate(call[confirmed], labels.cell[confirmed]),
            "reported_transients_found": S.rate(call[weak], labels.cell[weak]), "calls_with_a_known_answer": int(known.sum()),
            "of_these": {k: S.rate(answer[known] == k, labels.cell[known]) for k in ("real transient", "AGN", "unchanged star", "variable star")}}


def judge(pred: pd.DataFrame, sets: pd.Series, labels: pd.DataFrame, flags: pd.DataFrame) -> dict:
    card = S.scorecard(pred, labels, flags, labels.dev)
    cosmos = labels.cell == "COSMOS"
    card["contradicted_by_field"] = {name: S.contradictions(pred[m], labels.star[m], flags[flags.index.isin(pred.index[m])])["any"]
                                     for name, m in (("COSMOS", cosmos), ("all other fields", ~cosmos))}
    card["sets_95"] = set_quality(sets, truth(labels), labels.cell)
    card["supernova_category"] = supernova_calls(pred.top_class, labels)
    return card


def difference(before: pd.Series, after: pd.Series, cells: pd.Series, draws: int = 4000, seed: int = 0) -> dict:
    """Change in percentage points, with a 95% interval from resampling whole sky cells."""
    t = pd.DataFrame({"d": after.astype(float) - before.astype(float), "cell": cells}).groupby("cell").d.agg(["sum", "size"]).to_numpy(float)
    k = np.random.default_rng(seed).integers(0, len(t), (draws, len(t)))
    b = 100 * t[k, 0].sum(1) / t[k, 1].sum(1)
    return {"n": int(t[:, 1].sum()), "points": float(100 * t[:, 0].sum() / t[:, 1].sum()), "interval": [float(np.percentile(b, q)) for q in (2.5, 97.5)]}


def differences(site: pd.Series, vote: pd.Series, stage: pd.Series, labels: pd.DataFrame) -> dict:
    """The rows that matter. `vote` is the live score with the stage's rule that all transients vote together."""
    fresh, typed = ~labels.dev.astype(bool), labels.domain == "transient"
    weak = labels.weak_transient.astype(bool) & ~typed
    transient = lambda c: c.map(S.family) == "transient"
    rows = {"AGN found": ((labels.domain == "agn") & fresh, lambda c: c == "AGN"), "AGN called transients": ((labels.domain == "agn") & fresh, transient),
            "confirmed transients kept": (typed, transient), "reported transients kept": (weak, transient)}
    rows.update({f"{c} found": ((labels.domain == "variable") & (labels.cls == c) & fresh, lambda s, c=c: s == c) for c in ("RRL", "EB")})
    out = {}
    for name, (m, hit) in rows.items():
        a, b = hit(site)[m], hit(stage)[m]
        out[name] = {"site": float(100 * a.mean()), "stage": float(100 * b.mean()), **difference(a, b, labels.cell[m])}
    out["reported transients kept, both sides vote as a family"] = difference(transient(vote)[weak], transient(stage)[weak], labels.cell[weak])
    return out


def warnings(site: pd.Series, stage: pd.Series, p: np.ndarray, labels: pd.DataFrame, flags: pd.DataFrame, near: pd.Series) -> dict:
    """What the references cannot confirm, and where the stage is weak. These counts stand behind the README's warnings."""
    agn, fresh = labels.domain == "agn", ~labels.dev.astype(bool)
    real = (labels.domain == "transient") | labels.weak_transient.astype(bool)
    plain = site.isin(S.SUPERNOVA) & ~labels.star.astype(bool) & ~flags.flip.eq(True)
    changed, alone = plain & ~stage.isin(S.SUPERNOVA), (stage == "Residual") & ~near
    other, sdss = (labels.cls == "other") & fresh, agn & fresh & (labels.source == "sdss")
    one = pd.DataFrame(p, labels.index, M.OUT).T.groupby(lambda c: "Transient" if c in M.TRANSIENT else c).sum().T
    known = truth(labels)[p.sum(1) > 0].dropna()
    said, right = one.max(axis=1)[known.index], one.idxmax(axis=1)[known.index] == known
    sure = said.between(0.90, 0.97)
    n = lambda m: int(m.sum())
    return {"supernova_calls_without_contradiction": n(plain), "of_these_changed": n(changed), "changed_agn": n(changed & agn), "changed_real_transients": n(changed & real),
            "residual_without_gaia_match": n(alone), "of_these_with_a_label": n(alone & (labels.domain.notna() | real)),
            "other_star": n(other), "other_star_found": n(other & (stage == "Other star")),
            "sdss_quasars": n(sdss), "sdss_quasars_found": {"site": n(sdss & (site == "AGN")), "stage": n(sdss & (stage == "AGN"))},
            "stated_against_right": {"all": [n(said > 0), float(said.mean()), float(right.mean())], "stated_90_to_97": [n(sure), float(said[sure].mean()), float(right[sure].mean())]}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--more", help="folder with further real variables for the ranking part")
    ap.add_argument("--out")
    ap.add_argument("--model")
    ap.add_argument("--answers", help="also save the held-out answers of every object")
    a = ap.parse_args()
    d = load(a.data)
    o, labels, live, flags = d["objects"], d["labels"], d["live"], physics_flags(d["features"])
    scored = np.isfinite(live).all(1)  # where the live model gives no class, the stage gives none either
    called = lambda p: pd.Series(np.where(scored, M.decide(p), o.top_class), index=o.index)
    pad = np.column_stack([np.nan_to_num(live), np.zeros((len(o), 2))])
    result = {"site": judge(o[["top_class", "top_prob"]].assign(cell=labels.cell), pd.Series([s if k else [] for s, k in zip(o.conformal_set_95, scored)], index=o.index), labels, flags)}
    with ProcessPoolExecutor(3) as pool:
        for name, blind in (("stage", False), ("stage_without_gaia", True)):
            p = np.zeros((len(o), len(M.OUT)))
            for rows, q in pool.map(_job, [a.data] * FOLDS, [blind] * FOLDS, [a.more] * FOLDS, range(FOLDS)):
                p[rows] = q
            top = called(p)
            prob = p[np.arange(len(p)), [M.OUT.index(c) if c in M.OUT else 0 for c in top]]
            pred = pd.DataFrame({"top_class": top, "top_prob": np.where(scored, prob, o.top_prob), "cell": labels.cell})
            sets = pd.Series([M.confidence_set(q) if k else [] for q, k in zip(p, scored)], index=o.index)
            result[name] = judge(pred, sets, labels, flags)
            result[name]["differences"] = differences(o.top_class, called(pad), top, labels)
            result[name]["warnings"] = warnings(o.top_class, top, p, labels, flags, d["gaia"].sep <= 0.7)
            if a.answers and not blind:
                pd.DataFrame(p, index=o.index, columns=M.OUT).assign(site=o.top_class, stage=top).to_parquet(a.answers)
    pct = lambda r: "-" if r["rate"] is None else f"{100 * r['rate']:.1f}% of {r['n']}"
    for name, r in result.items():
        print(f"\n{name}: {sum(g['passed'] for g in r['gates'])} of {len(r['gates'])} checks. Failed: {[g['gate'] for g in r['gates'] if not g['passed']]}")
        print("  contradicted supernova calls:", {k: pct(v) for k, v in {"all": r["contradictions"]["any"], **r["contradicted_by_field"]}.items()},
              "| unchanged stars as transients:", pct(r["references"]["static"]["called_transient"]))
        print("  variables:", {k: pct(v) for k, v in r["references"]["variable"]["by_class"].items()})
        print(f"  95% sets: mean size {r['sets_95']['mean_size']:.2f}, hold the truth:", {k: pct(v) for k, v in r["sets_95"]["holds_truth"].items()})
        sn = r["supernova_category"]
        print(f"  supernova as one category: confirmed found {pct(sn['confirmed_supernovae_found'])}, the calls with a known answer are:", {k: pct(v) for k, v in sn["of_these"].items()})
        if "warnings" in r:
            print("  warnings:", r["warnings"])
        for k, v in r.get("differences", {}).items():
            print(f"  {k}: " + (f"{v['site']:.1f} -> {v['stage']:.1f}, " if "site" in v else "") + f"{v['points']:+.1f} ({v['interval'][0]:+.1f} to {v['interval'][1]:+.1f}), n={v['n']}")
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    if a.model:
        A.PhysicsStage(fit(d["features"], d["gaia"], labels, live, sky_folds(labels.cell), more=load_more(a.more))).save(a.model)


if __name__ == "__main__":
    main()
