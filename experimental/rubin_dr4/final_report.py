"""Judge what the broker would show, next to what the learned parts say on their own.

    python -m experimental.rubin_dr4.final_report --data eval --predictions folds.pkl --out results_final_output.json

`folds.pkl` holds one tuple per sky fold. Its first two entries are the row numbers and answers of `evaluate.held_out`, so every
object is scored by trees that never saw its part of the sky. `stage.final` is the last step of the broker's own scorer.

Most labels come from Gaia, and the last step uses Gaia. So each class is split by where its label comes from. As in
`evaluate.truth`, labels of AGN and variable stars do not count when the object was used to develop the live model. Labels of
transients and unchanged stars count in any case. The totals of objects, catalogue answers and changed answers cover every scored
object. Load only prediction files that you made yourself.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from broker.second_opinion import stage as M
from experimental.rubin_dr4 import scorecard as S
from experimental.rubin_dr4.evaluate import difference, load, truth


def report(p: np.ndarray, gaia: pd.DataFrame, labels: pd.DataFrame) -> dict:
    learned = pd.Series(M.decide(p), index=labels.index)
    _, called, from_catalog = M.final(p, gaia)
    final = pd.Series(called, index=labels.index)
    simple = lambda c: c.where(~c.isin(M.TRANSIENT), "Transient")
    answer = truth(labels).dropna()
    # A reported transient carries the label of the report, whatever else its position matches.
    by_gaia = labels.source.astype(str).str.startswith("gaia") & (truth(labels) != "Transient")
    near = gaia.sep <= M.MATCH_ARCSEC
    before, after = simple(learned)[answer.index] == answer, simple(final)[answer.index] == answer
    out = {"objects": len(labels), "with_a_label": len(answer), "labels_from_gaia": int(by_gaia[answer.index].sum()),
           "answers_from_the_catalog": int(from_catalog.sum()), "answers_changed": int((learned != final).sum()), "classes": {}}
    groups = {"label from Gaia": by_gaia, "label from elsewhere": ~by_gaia, "label from elsewhere, no Gaia match": ~by_gaia & ~near}
    for name in sorted(answer.unique()):
        for group, m in groups.items():
            k = answer.index[(answer == name) & m[answer.index]]
            if len(k):
                cell = labels.cell[k]
                out["classes"].setdefault(name, {})[group] = {"learned": S.rate(before[k], cell), "final": S.rate(after[k], cell),
                                                              "change": difference(before[k], after[k], cell)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    d = load(a.data)
    folds = pickle.loads(Path(a.predictions).read_bytes())
    rows, p = np.concatenate([f[0] for f in folds]), np.concatenate([f[1] for f in folds])
    if len(np.unique(rows)) != len(rows) or not np.isfinite(p).all():
        raise ValueError("Every object must be scored exactly once")
    o = report(p, d["gaia"].iloc[rows], d["labels"].iloc[rows])
    for name, parts in o["classes"].items():
        for group, r in parts.items():
            print(f"{name:12s} {group:38s} n={r['final']['n']:5d}  learned {100 * r['learned']['rate']:5.1f}%  final {100 * r['final']['rate']:5.1f}%")
    print({k: v for k, v in o.items() if k != "classes"})
    if a.out:
        Path(a.out).write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    main()
