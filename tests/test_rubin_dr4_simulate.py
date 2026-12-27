"""The Rubin-like simulator, its shards and the cloud hand-over. Nothing here touches a network."""
import io
import json
import pickle
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experimental.rubin_dr4 import cloud as C
from experimental.rubin_dr4 import make_shard as K
from experimental.rubin_dr4 import simulate as S

ROOT = Path(__file__).resolve().parents[1]
LOCAL = [c for c in S.COUNTS if c not in S.SLOW]  # the others need optional packages


def pointing(n=120, days=60.0, err=250.0, seed=0, dates=True):
    r = np.random.default_rng(seed)
    t = np.sort(61000 + days * r.uniform(size=n))
    return S.Pointing(t, r.choice(list("griz"), n), np.full(n, err), {b: (60600.0, 60700.0) for b in "griz"} if dates else {})


@pytest.fixture
def tables(tmp_path):
    rows = []
    for k in range(6):
        p = pointing(60, seed=k, dates=k % 2 == 0)
        lo, hi = (60600.0, 60700.0) if k % 2 == 0 else (np.nan, np.nan)
        rows.append(pd.DataFrame(dict(patch=f"p{k}", mjd=p.t, band=p.band, err=p.err, tmin=lo, tmax=hi)))
    pd.concat(rows).to_parquet(tmp_path / "visits.parquet")
    pd.DataFrame(dict(ra=np.arange(6) * 30.0, dec=-30.0), index=pd.Index([f"p{k}" for k in range(6)], name="patch")).to_parquet(tmp_path / "patches.parquet")
    return str(tmp_path / "visits.parquet"), str(tmp_path / "patches.parquet")


@pytest.mark.parametrize("mag", [22.0, 17.0])  # the unreported error alone makes the bright one look variable
def test_a_constant_source_is_not_an_alert(mag):
    p, r = pointing(400), np.random.default_rng(0)
    assert all(S.observe(p, lambda t, b: np.full(len(t), S.njy(mag)), r) is None for _ in range(20))


def test_difference_flux_is_measured_against_the_template():
    p, r = pointing(4000, err=100.0), np.random.default_rng(0)
    step = lambda t, b: np.where(np.asarray(t) < 60900, 1000.0, 4000.0)
    t, band, d, e, seen = S.observe(p, step, r, floor=0.0)
    assert d.mean() == pytest.approx(3000, rel=0.01) and seen.all()
    assert ((d - 3000) / e).std() == pytest.approx(1.0, abs=0.04)
    fade = S.observe(p, lambda t, b: step(t, b) * 0 + np.where(np.asarray(t) < 60900, 4000.0, 1000.0), r)
    assert (fade[2] < 0).all()


def test_forced_photometry_starts_at_the_first_detection():
    p, r = pointing(300, err=100.0), np.random.default_rng(1)
    late = lambda t, b: np.where(np.asarray(t) > 61030, 5000.0, 0.0)
    c = S.observe(p, late, r)
    assert c[4][0] and c[0][0] > 61029
    only = S.observe(p, late, np.random.default_rng(1), forced=False)
    assert only[4].all() and len(only[0]) <= len(c[0])


def test_saturated_visits_are_dropped():
    p, r = pointing(300), np.random.default_rng(1)
    bright = lambda t, b: np.where(np.asarray(t) > 61040, S.njy(14.0), np.where(np.asarray(t) > 61010, S.njy(18.0), 0.0))
    assert S.observe(p, bright, r)[0].max() <= 61040


def test_template_dates_are_guessed_only_when_unknown():
    p, r = pointing(), np.random.default_rng(0)
    e = p.template_epochs("g", r)
    assert (e >= 60600).all() and (e <= 60700).all()
    assert (p.template_epochs("u", r) < p.t[0]).all()


@pytest.mark.parametrize("label", LOCAL)
def test_every_class_gives_finite_positive_flux(label):
    make, r = S.make_generator(label), np.random.default_rng(3)
    for seed in range(4):
        p = pointing(40, seed=seed)
        name, flux, _ = make(p, r)
        assert name == label
        for b in S.BANDS:
            f = flux(p.t, b)
            assert f.shape == p.t.shape and np.isfinite(f).all() and (f >= 0).all()


def test_a_lensed_star_keeps_its_colour():
    """Every band brightens by nearly the same factor, as gravity bends all colours alike."""
    r, ratio = np.random.default_rng(0), []
    for _ in range(300):
        _, flux, info = S.microlensing(pointing(), r)
        t = np.array([info["t0"], info["t0"] + 50 * info["t_e"]])
        gain = {b: np.divide(*flux(t, b)) - 1 for b in "gi"}
        ratio.append(gain["g"] / gain["i"])
    assert np.std(np.log(ratio)) < 0.25


def test_a_binary_lens_is_labelled_only_when_the_second_lens_shows():
    pytest.importorskip("VBBinaryLensing")
    p, r = [pointing(150, days=120.0, seed=k) for k in range(10)], np.random.default_rng(1)
    out, tries = S.simulate("uLens-Binary", 10, p, np.full(10, 0.1), r)
    assert len(out) == 10 and tries > 20  # most are thrown away
    single = 0
    while single < 10:
        name, flux, info = S.microlensing(p[single], r)
        curve = S.observe(p[single], flux, r)
        if curve is not None and len(curve[0]) > 5:
            assert S.second_lens_excess(curve, flux, info) < 0.01 * S.SECOND_LENS
            single += 1


def test_flares_are_brightenings():
    p, r = [pointing(200, days=150.0, seed=k) for k in range(10)], np.random.default_rng(2)
    out, _ = S.simulate("M-dwarf", 30, p, np.full(10, 0.1), r)
    assert np.median([(d[seen] < 0).mean() for _, (_, _, d, _, seen), _ in out]) < 0.12


def test_a_type_iax_fades_as_fast_as_observed():
    """Half the peak flux in r after 11.5 rest-frame days (25 objects of the ZTF bright sample)."""
    r, volume, days = np.random.default_rng(3), S.Volume(0.01, 0.0), []
    t = np.arange(60900, 61400, 0.5)
    for _ in range(40):
        _, flux, info = S.hot_transient(pointing(), r, volume, "SNIax")
        f = flux(t, "r")
        k = f.argmax()
        if 0 < k < len(t) - 60:
            days.append(np.flatnonzero(f[k:] < f[k] / 2)[0] * 0.5 / (1 + info["z"]))
    assert len(days) > 20 and 8 < np.median(days) < 16


def test_distances_match_a_standard_cosmology():
    """Reference values from astropy, FlatLambdaCDM(H0=70, Om0=0.3)."""
    v = S.Volume(1.0, 1.0)  # slope 1 cancels the time dilation, so the draws follow the volume alone
    assert np.interp([0.01, 0.1, 0.5, 1.0], v.z, v.modulus) == pytest.approx([33.175, 38.315, 42.261, 44.1], abs=2e-3)
    assert np.interp([0.1, 0.5], v.z, v.cdf) == pytest.approx([0.002, 0.1868], abs=6e-3)


def test_simulated_subtypes_carry_the_same_class_as_real_labels():
    from experimental.rubin_dr4.labels import transient_family

    for cls, subtypes in S.CORE_COLLAPSE.items():
        assert {transient_family(t) for t in subtypes} == {cls}
        assert set(S.MIX[cls]) == set(subtypes) and sum(S.MIX[cls].values()) == pytest.approx(1)


def test_supernova_templates_cover_every_subtype():
    rows = [dict(name=f"v19-{t}-{k}-corr", type=t) for t in ("SN II", "SN IIn", "SN IIb", "SN Ib", "SN Ic", "SN Ic-BL") for k in range(3)]
    rows += [dict(name="nugent-sn2p", type="SN IIP"), dict(name="v19-x", type="SN Ib"), dict(name="other", type=None)]
    t = S.template_names(rows)
    assert all(len(v) == 3 for v in t.values()) and t["SN IIL"] == t["SN IIP"]
    with pytest.raises(RuntimeError):
        S.template_names(rows[3:])


def test_the_simulator_covers_the_live_classes():
    from broker.second_opinion.stage import LIVE

    assert set(S.COUNTS) == set(LIVE)


def test_pointings_keep_their_own_template_dates(tables):
    names, pointings, w = S.load_pointings(tables[0])
    assert names == [f"p{k}" for k in range(6)] and w.sum() == pytest.approx(1)
    assert set(pointings[0].template) and not pointings[1].template
    assert all((np.diff(p.t) >= 0).all() for p in pointings)


def test_shards_repeat_exactly_and_differ_from_each_other(tables, tmp_path):
    a = dict(visits=tables[0], patches=tables[1], shards=2, scale=0.01, seed=5, workers=1, classes=["RRL", "AGN"])
    for name, shard in (("a", 0), ("b", 0), ("c", 1)):
        K.make(shard=shard, out=str(tmp_path / f"{name}.npz"), **a)
    x, y, z = (np.load(tmp_path / f"{n}.npz") for n in "abc")
    np.testing.assert_array_equal(x["obs"], y["obs"])
    assert len(x["t"]) != len(z["t"]) or not np.allclose(x["t"], z["t"])
    assert x["n"].sum() == len(x["t"]) and set(x["label"]) == {"RRL", "AGN"}


def test_shards_use_the_flux_unit_and_metadata_of_live_alerts(tables, tmp_path):
    from pipeline.lsst.features_lsst import GLOBAL_FLUX_SCALE

    K.make(tables[0], tables[1], 0, 1, 0.005, 1, 1, str(tmp_path / "s.npz"), classes=["RRL"])
    d = np.load(tmp_path / "s.npz")
    err_njy = np.expm1(5 * d["obs"][:, 3]) / 10 ** (-0.4 * 3.9)
    assert 240 < np.median(err_njy) < 600
    peak = 27.5 - 2.5 * np.log10(np.abs(np.sinh(d["obs"][:, 0])).max() * GLOBAL_FLUX_SCALE)
    assert 14 < peak < 24
    other = [i for i in range(d["meta"].shape[1]) if i != K.ABS_B]
    assert (d["meta"][:, other] == 0).all() and (d["meta"][:, K.ABS_B] > 0).all()


# ---------- cloud ----------

class Fake:
    """S3, EC2 and SSM in memory."""

    def __init__(self, machines=(), limit=99):
        self.files, self.live, self.limit, self.started, self.stopped, self.asked = {}, list(machines), limit, [], [], []

    def finish(self, run, shards):
        self.files.update({f"rubin-dr4/{run}/shards/{C.shard_name(k)}": b"x" * 10 for k in shards})
        return self

    def list_objects_v2(self, Bucket, Prefix):
        return dict(Contents=[dict(Key=k, Size=len(v)) for k, v in self.files.items() if k.startswith(Prefix)])

    def put_object(self, Bucket, Key, Body):
        self.files[Key] = Body

    def get_object(self, Bucket, Key):
        return dict(Body=io.BytesIO(self.files[Key]))

    def get_parameter(self, **k):
        return dict(Parameter=dict(Value="image"))

    def describe_instances(self, Filters):
        self.asked.append({f["Name"]: f["Values"] for f in Filters})
        return dict(Reservations=[dict(Instances=[dict(InstanceId=i, State=dict(Name="running")) for i in self.live])])

    def run_instances(self, **k):
        if len(self.started) == self.limit:
            raise RuntimeError("MaxSpotInstanceCountExceeded")
        self.started.append(k)
        return dict(Instances=[dict(InstanceId=f"m{len(self.started)}")])

    def terminate_instances(self, InstanceIds):
        self.stopped += InstanceIds

    def generate_presigned_url(self, action, ExpiresIn, Params):
        return f"https://x/{Params['Key']}?{action}&{ExpiresIn}"


OPTIONS = dict(nodes=2, shards=5, scale=1.0, seed=1, minutes=30, role="role")


def launch(f, tables, run="run-1", **other):
    f.started.clear()
    clouds = other.pop("clouds", [("us-east-1", f, f)])
    return C.launch(f, clouds, "store", run, *tables, **{**OPTIONS, **other})


def test_machines_always_switch_themselves_off(tables):
    f = Fake()
    r = launch(f, tables)
    assert len(f.started) == 2 and r["ceiling_usd"] == pytest.approx(0.10) and r["problem"] is None
    for k in f.started:
        assert k["InstanceInitiatedShutdownBehavior"] == "terminate" and k["MetadataOptions"]["HttpTokens"] == "required"
        assert k["BlockDeviceMappings"][0]["Ebs"]["DeleteOnTermination"]
        text = k["UserData"]
        assert text.index("sleep 1800; shutdown -h now") < text.index("dnf install") and "trap finish EXIT" in text
    jobs = [re.search(r"for s in ([\d ]+);", k["UserData"]).group(1).split() for k in f.started]
    assert sorted(sum(jobs, [])) == list("01234")


def test_a_second_launch_only_fills_gaps(tables):
    f = Fake()
    launch(f, tables)
    launch(f.finish("run-1", (0, 1, 2, 4)), tables)
    assert len(f.started) == 1 and "for s in 3;" in f.started[0]["UserData"]
    assert launch(f.finish("run-1", [3]), tables)["launched"] == [] and not f.started


def test_one_run_never_mixes_two_simulations(tables):
    f = Fake()
    launch(f, tables)
    f.finish("run-1", (0, 1))
    changed = pd.read_parquet(tables[0]).assign(err=300.0)
    for other in (dict(seed=2), dict(scale=2.0), dict(shards=6)):
        with pytest.raises(ValueError, match="new run name"):
            launch(f, tables, **other)
    changed.to_parquet(tables[0])
    with pytest.raises(ValueError, match="new run name"):
        launch(f, tables)
    with pytest.raises(ValueError, match="new run name"):  # shards from before settings were kept
        launch(Fake().finish("old", [0]), tables, run="old")
    assert not f.started and launch(f, tables, run="run-2")["launched"]


def test_a_launch_that_stops_halfway_reports_what_runs(tables):
    f = Fake(limit=1)
    r = launch(f, tables)
    assert r["launched"] == ["m1"] and r["ceiling_usd"] == pytest.approx(0.05) and "MaxSpot" in r["problem"]


@pytest.mark.parametrize("bad", [dict(nodes=5), dict(nodes=0), dict(minutes=500)])
def test_launch_limits(tables, bad):
    f = Fake()
    with pytest.raises(ValueError):
        launch(f, tables, **bad)
    assert not f.started


def test_a_running_run_is_not_launched_twice(tables):
    f = Fake(machines=["m9"])
    with pytest.raises(RuntimeError):
        launch(f, tables)
    assert not f.started


def test_stop_reaches_only_this_run():
    f = Fake(machines=["m1"])
    assert C.stop(f, "run-1") == ["m1"] == f.stopped
    assert f.asked[0]["tag:Project"] == ["rubin-dr4"] and f.asked[0]["tag:Run"] == ["run-1"]
    for bad in ("", "../other", "Run 1", "*", "run-?"):
        with pytest.raises(ValueError):
            C.stop(f, bad)
    assert f.stopped == ["m1"]


def test_the_bundle_holds_only_code_and_pointings(tables):
    with tarfile.open(fileobj=io.BytesIO(C.bundle(*tables))) as tar:
        names = tar.getnames()
    assert {"visits.parquet", "patches.parquet", "experimental/rubin_dr4/make_shard.py"} <= set(names)
    assert all(n.endswith((".py", ".parquet")) for n in names)


def test_links_need_a_complete_run_and_stay_private(tables, tmp_path, monkeypatch, capsys):
    f = Fake()
    session = type("Session", (), {"get_credentials": lambda self: type("Keys", (), dict(token="temporary"))()})
    monkeypatch.setitem(sys.modules, "boto3", type("boto3", (), dict(client=lambda *a, **k: f, Session=session)))
    monkeypatch.setenv("BINML_V2_BUCKET", "store")
    out = tmp_path / "links.json"
    ask = lambda: C.main(["links", "--run", "run-1", "--out", str(out), "--hours", "2"])
    launch(f, tables)
    for done in ((), (0, 1, 2, 3)):
        with pytest.raises(ValueError, match="finished shards"):
            f.finish("run-1", done)
            ask()
    f.finish("run-1", [4])
    ask()
    found = json.loads(out.read_text())
    assert [x["name"] for x in found] == [C.shard_name(k) for k in range(5)] and found[0]["url"].endswith("get_object&7200")
    assert out.stat().st_mode & 0o777 == 0o600
    said = capsys.readouterr()
    assert "https" not in said.out + said.err and "end with your AWS login" in said.err


def test_training_keeps_finished_networks_and_names_the_real_data(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    from experimental.rubin_dr4 import modal_finetune as F

    calls = []

    class Train:
        @staticmethod
        def map(jobs, order_outputs, return_exceptions):
            calls.append(jobs)
            for j in jobs:
                c = {k: v for k, v in j.items() if k != "links"}
                yield RuntimeError("https://secret") if j["fold"] == 3 and len(calls) == 1 else dict(cfg=c, seconds={}, loss=[])
    monkeypatch.setattr(F, "train", Train)
    (tmp_path / "job.npz").write_bytes(b"table")
    links = tmp_path / "links.json"
    start = lambda **k: F.main.info.raw_f(**{**dict(job=str(tmp_path), out=str(tmp_path / "out"), plan="cv1", upload=False, links=str(links)), **k})
    links.write_text("[]")
    with pytest.raises(SystemExit, match="holds no links"):
        start()
    links.write_text(json.dumps([dict(run="run-1", name="shard_0000.npz", url="https://secret")]))
    with pytest.raises(SystemExit, match="1 of 5 failed"):
        start()
    start()
    assert [len(c) for c in calls] == [5, 1] and calls[1][0]["fold"] == 3
    saved = pickle.loads((tmp_path / "out" / "a_f3_s1.pkl").read_bytes())["cfg"]
    assert saved["sims"] == "new" and saved["run"] == ["run-1"] and saved["shards"] == 1 and "links" not in saved
    with pytest.raises(SystemExit, match="--tag"):
        start(steps=300)
    start(links="", tag="b")
    assert all(j["sims"] == "old" for j in calls[-1])  # without links only the old simulations are used


def test_no_account_details_in_the_code():
    for f in (ROOT / "experimental" / "rubin_dr4").glob("*.py"):
        assert not re.search(r"\b\d{12}\b|\bsg-[0-9a-f]{8,}|\bAKIA[0-9A-Z]{16}\b", f.read_text()), f.name


def test_empirical_alerts_are_symmetric_and_depend_on_template_and_epoch():
    t = S.ALERT_CHANGE_MJD
    p = S.alert_probability(np.array([10., -10., 10., 10.]), 1., np.array([100., 100., 1000., 100.]), [t, t, t, t+1])
    assert np.isfinite(p).all() and np.all((0 <= p) & (p <= 1))
    assert p[0] == p[1] and p[2] < p[0] and p[0] != p[3]
    assert S.alert_probability(5., 1., 0., t+1) < S.alert_probability(10., 1., 0., t+1)


def test_empirical_detection_keeps_later_forced_points_and_band_noise():
    t = 61100.0 + np.arange(200)
    bands = np.tile(['g', 'y'], 100)
    p = S.Pointing(t, bands, np.ones(200), {b: (60700., 60800.) for b in 'gy'})
    draws = []
    def step(times, b):
        if times[0] < 61000:
            draws.append(len(times))
        return np.where(times < 61000, 2000., 5000.)
    obs = S.observe(p, step, np.random.default_rng(90), empirical_alerts=True)
    assert draws == [2, 2]
    time, band, _, err, detected = obs
    assert detected[0] and not detected.all() and time[-1] == t[-1]
    assert err[band == 'y'].min() > err[band == 'g'].max()
    subset = S.observe(p, step, np.random.default_rng(90), empirical_alerts=True, forced=False)
    np.testing.assert_array_equal(time[detected], subset[0])


def test_selected_classes_are_part_of_the_simulation_identity(tables):
    f = Fake()
    classes = ['uLens-Single', 'uLens-Binary', 'EB']
    launch(f, tables, classes=classes)
    assert all('--classes uLens-Single uLens-Binary EB --out' in x['UserData'] for x in f.started)
    with pytest.raises(ValueError, match='other options'):
        launch(f, tables, classes=['EB'])
    for bad in ([], ['unknown'], ['EB', 'EB'], ['EB; false']):
        with pytest.raises(ValueError, match='distinct'):
            launch(Fake(), tables, classes=bad)


def test_a_fleet_over_regions_gives_every_shard_to_one_machine(tables):
    a, b = Fake(), Fake()
    r = launch(a, tables, clouds=[("us-east-1", a, a), ("eu-north-1", b, b)], days=30)
    scripts = [x["UserData"] for x in a.started + b.started]
    shards = sorted(int(k) for x in scripts for k in re.search(r"for s in ([\d ]+);", x)[1].split())
    assert b.started and len(r["launched"]) == len(scripts) and shards == list(range(5)) and r["unassigned"] == 0
    assert all("--days 30.0 --out" in x and "AWS_DEFAULT_REGION=us-east-1" in x for x in scripts)
    assert all("$(nproc --all)" in x for x in scripts)  # plain nproc obeys OMP_NUM_THREADS=1 and would leave a core idle
    with pytest.raises(ValueError, match="other options"):
        launch(a, tables)


def test_thirty_day_window_comes_before_the_rule_about_real_changes():
    t = 61100.0 + np.arange(0, 100, 2.0)
    p = S.Pointing(t, np.full(50, "r"), np.ones(50), {"r": (60700.0, 60800.0)})
    late = lambda times, b: np.where(times < 61000, 2000.0, np.where(times > 61140, 9000.0, 2000.0))
    early = lambda times, b: np.where(times < 61000, 2000.0, 5000.0)
    got = S.observe(p, early, np.random.default_rng(1), forced=False, days=30)
    assert np.ptp(got[0]) <= 30 and got[4].all() and len(got[0]) == 16
    whole = S.observe(p, early, np.random.default_rng(1), forced=False)
    assert len(whole[0]) == 50
    first = S.observe(p, late, np.random.default_rng(1), forced=False, days=30)
    assert first is None or first[0][0] > 61100


def test_prefetch_also_gets_the_filters():
    got = []
    sn = object.__new__(S.Supernovae)
    sn.sources, sn.source = {"SNIa": ["a"]}, got.append
    sn.sn = type("Sncosmo", (), dict(get_bandpass=staticmethod(got.append)))
    assert sn.prefetch() == 2 and got == ["salt3-nir", "a"] + [f"lsst{b}" for b in "ugrizy"]
