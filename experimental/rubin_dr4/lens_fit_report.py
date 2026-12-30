"""Score the comparison of `lens_fit_protocol.md` from the output of `modal_lens_fit.py`.

    python -m experimental.rubin_dr4.lens_fit_report --result result.pkl --labels real.parquet --out results_lens_fit.json

With --wait it scores the follow-up after 60 and 90 days instead.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from experimental.rubin_dr4.lens_fit import verdict

LENS = ("uLens-Single", "uLens-Binary")


def change(before, after, cell, draws: int = 4000) -> dict:
    """Shares in percent and their difference, with a 95% interval from resampling whole sky cells."""
    t = pd.DataFrame(dict(a=np.asarray(before, float), b=np.asarray(after, float), c=np.asarray(cell))).groupby("c").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    k = np.random.default_rng(0).integers(0, len(t), (draws, len(t)))
    d = 100 * (t.b - t.a).to_numpy()[k].sum(1) / t.n.to_numpy()[k].sum(1)
    n = int(t.n.sum())
    return dict(n=n, cells=len(t), live=100 * t.a.sum() / n, new=100 * t.b.sum() / n, points=100 * (t.b.sum() - t.a.sum()) / n, interval=np.percentile(d, [2.5, 97.5]).tolist())


def flags(score, keep, real, share: float):
    """Flagged objects when `share` of the real ones is flagged after the rule."""
    s = np.where(keep, score, -np.inf)
    cut = np.quantile(s[real], 1 - share, method="higher")
    return s > cut if np.isfinite(cut) else s > -np.inf


def report(sims: pd.DataFrame, real: pd.DataFrame, labels: pd.DataFrame) -> dict:
    a, is_real = joined(sims, real, labels)
    is_lens = ~is_real & a.group.isin(LENS).to_numpy()
    rules = {"no rule": np.ones(len(a), bool), "fit without outburst": verdict(a, False), "full rule": verdict(a)}
    parts = {"simulated lenses": is_lens, "simulated single": ~is_real & (a.group == "uLens-Single").to_numpy(), "simulated binary": ~is_real & (a.group == "uLens-Binary").to_numpy(),
             "simulated, not lenses": ~is_real & ~is_lens, "real": is_real, "real transients": is_real & (a.group == "transient").to_numpy()}
    out = dict(objects={k: int(m.sum()) for k, m in parts.items()},
               pass_the_rule={n: {k: round(100 * float(v[m].mean()), 2) for k, m in parts.items()} for n, v in rules.items()}, cuts={})
    for share in (0.01, 0.001):
        live = flags(a.base.to_numpy(), rules["no rule"], is_real, share)
        table = {}
        for net, column in (("live", "base"), ("retrained", "full")):
            for n, keep in rules.items():
                f = flags(a[column].to_numpy(), keep, is_real, share)
                table[f"{net}, {n}"] = {**{k: change(live[m], f[m], a.cell[m]) for k, m in parts.items()},
                                        "by kind": {("real " if m0 else "sim ") + g: round(100 * float(f[(is_real == m0) & (a.group == g)].mean()), 2) for m0 in (True, False) for g in sorted(a.group[is_real == m0].unique())}}
        out["cuts"][f"{100 * share:g}%"] = table
    x = out["cuts"]["1%"]["retrained, full rule"]
    out["worth_a_sealed_test"] = {"more simulated lenses": x["simulated lenses"]["interval"][0] > 0, "simulated others not more often": x["simulated, not lenses"]["interval"][0] <= 0,
                                  "real transients not more often": x["real transients"]["interval"][0] <= 0}
    return out


def joined(sims: pd.DataFrame, real: pd.DataFrame, labels: pd.DataFrame):
    """Real objects first, then the simulated ones, with sky cells. Real objects that were used for development are left out."""
    r = real.set_index("id").join(labels[["group", "cell", "dev"]], how="inner")
    r = r[~r.dev.astype(bool)]
    s = sims.assign(cell=sims.patch.str.rsplit("_", n=2).str[0], group=sims.kind)
    a = pd.concat([r.reset_index(drop=True), s], ignore_index=True)
    return a, np.arange(len(a)) < len(r)


def kept(ok, cell, draws: int = 4000) -> dict:
    """Share in percent, with a 95% interval from resampling whole sky cells."""
    t = pd.DataFrame(dict(a=np.asarray(ok, float), c=np.asarray(cell))).groupby("c").a.agg(["sum", "size"])
    k = np.random.default_rng(0).integers(0, len(t), (draws, len(t)))
    share = 100 * t["sum"].to_numpy()[k].sum(1) / t["size"].to_numpy()[k].sum(1)
    return dict(n=int(t["size"].sum()), kept=int(t["sum"].sum()), percent=round(100 * float(t["sum"].sum() / t["size"].sum()), 1),
                interval=[round(float(v), 1) for v in np.percentile(share, [2.5, 97.5])])


def waiting(sims: pd.DataFrame, real: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """The follow-up. An object flagged at 30 days is dropped if it has later points and a single lens no longer fits (p below 0.001)."""
    from scipy.stats import chi2
    a, is_real = joined(sims, real, labels)
    is_lens = ~is_real & a.group.isin(LENS).to_numpy()
    cut = float(np.quantile(a.full[is_real], 0.99, method="higher"))
    flagged = (a.full > cut).to_numpy()
    out = dict(cut=cut, rule="objects without a detection after day 30 count as kept, as written in the protocol")
    parts = {"simulated lenses": is_lens, "simulated, not lenses": ~is_real & ~is_lens, "real": is_real}
    for name, part in parts.items():
        x = a[part & flagged]
        table = {}
        for day in (60, 90):
            n, bands = x[f"n_{day}"].to_numpy(float), x[f"bands_{day}"].to_numpy(float)
            fits = chi2.sf(x[f"lens_{day}"], np.maximum(n - 3 - bands, 1)) > 1e-3
            new = n > x.n.to_numpy(float)
            table[f"{day} days"] = dict(with_later_points=int(new.sum()), protocol=kept(fits | ~new, x.cell), fit_required_of_all=kept(fits, x.cell))
        out[name] = table
    lenses, others = (out[name]["90 days"]["protocol"] for name in ("simulated lenses", "simulated, not lenses"))
    # whole counts decide, because the percentages in the table are rounded
    out["useful"] = {"at least 80% of the lenses kept": 100 * lenses["kept"] >= 80 * lenses["n"], "at most half of the others kept": 2 * others["kept"] <= others["n"]}
    return out


def show(out: dict) -> None:
    print(out["objects"], "\npass the rule, %:", json.dumps(out["pass_the_rule"], indent=1))
    for cut, table in out["cuts"].items():
        print(f"\n== {cut} of real objects flagged")
        for name, x in table.items():
            print(f"{name:32s}", " | ".join(f"{k} {v['new']:.2f} ({v['interval'][0]:+.2f} to {v['interval'][1]:+.2f})" for k, v in x.items() if k in ("simulated lenses", "simulated binary", "simulated, not lenses", "real transients")))
    print(out["worth_a_sealed_test"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--out")
    p.add_argument("--wait", action="store_true")
    q = p.parse_args()
    d = pickle.loads(Path(q.result).read_bytes())
    o = (waiting if q.wait else report)(d["sims"], d["real"], pd.read_parquet(q.labels))
    print(json.dumps(o, indent=1)) if q.wait else show(o)
    if q.out:
        if Path(q.out).exists():
            raise SystemExit(f"{q.out} exists")
        Path(q.out).write_text(json.dumps(o, indent=1) + "\n")
