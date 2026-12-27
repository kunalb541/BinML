"""Simulate on AWS spot machines and hand the shards to Modal through S3.

    export BINML_V2_BUCKET=<your private bucket>
    python -m experimental.rubin_dr4.cloud launch --run NAME --visits visits.parquet --patches patches.parquet
    python -m experimental.rubin_dr4.cloud status --run NAME
    python -m experimental.rubin_dr4.cloud links  --run NAME --out ~/links.json
    modal run experimental/rubin_dr4/modal_finetune.py ... --links ~/links.json
    python -m experimental.rubin_dr4.cloud stop   --run NAME

AWS keys never leave this computer. The machines use an existing role that can only read and write the bucket.
Every machine switches itself off when it is done. A timer does it after --minutes even if the work hangs, and
`launch` prints what that can cost at most.

Modal gets links to single files. Anyone who has a link can read its file, so keep them out of the repository. They
stop working after --hours, or earlier when your AWS login ends. After `aws login` that is within 15 minutes, so
make the links right before `modal run`.

A run name belongs to one set of options and one version of the code. `launch` refuses to mix two in one run.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shlex
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDER = "rubin-dr4"
REGION = "us-east-1"
MACHINE = "c7i-flex.large"
HOURLY = 0.10  # USD, above the on-demand price of the machine and its disk
MAX_NODES = 4  # per region, 2 cores each, the spot limit of a new account is 8 per region
REGIONS = ("us-east-1", "us-east-2", "us-west-2", "eu-central-1", "eu-north-1", "ap-south-1", "ap-southeast-1", "ap-northeast-1", "ap-northeast-2")
IMAGE = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
PACKAGES = "numpy scipy pandas pyarrow astropy sncosmo VBBinaryLensing"


def bucket() -> str:
    name = os.environ.get("BINML_V2_BUCKET", "")
    if not name:
        raise SystemExit("Set BINML_V2_BUCKET to your private bucket")
    return name


def prefix(run: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,40}", run):
        raise ValueError("run names use lower-case letters, digits and hyphens")
    return f"{FOLDER}/{run}"


def shard_name(k: int) -> str:
    return f"shard_{k:04d}.npz"


def inputs(visits: str, patches: str) -> dict:
    """Name to path of everything a machine needs: the code and the table of real pointings."""
    code = [f for folder in ("pipeline", "experimental/rubin_dr4") for f in sorted((ROOT / folder).rglob("*.py"))]
    return {**{str(f.relative_to(ROOT)): f for f in code}, "visits.parquet": Path(visits), "patches.parquet": Path(patches)}


def bundle(visits: str, patches: str) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, f in inputs(visits, patches).items():
            tar.add(f, arcname=name)
    return out.getvalue()


def selected_classes(classes) -> list[str] | None:
    """Only known, unique class names can become shard arguments."""
    if classes is None:
        return None
    from experimental.rubin_dr4.simulate import COUNTS
    if not classes or isinstance(classes, str) or any(c not in COUNTS for c in classes) or len(set(classes)) != len(classes):
        raise ValueError("Expected one or more distinct Rubin classes")
    return list(classes)


def settings(visits: str, patches: str, shards: int, scale: float, seed: int, classes=None, days=None) -> dict:
    """Everything that decides the content of the shards."""
    h = hashlib.sha256()
    for name, f in inputs(visits, patches).items():
        h.update(f"{name}:{hashlib.sha256(f.read_bytes()).hexdigest()};".encode())
    return dict(shards=shards, scale=scale, seed=seed, inputs=h.hexdigest(), classes=selected_classes(classes), **({"days": days} if days else {}))


def user_data(store: str, run: str, node: int, todo, shards: int, scale: float, seed: int, minutes: int, classes=None, days=None) -> str:
    """Start-up script of one machine. It always ends with a shutdown, which also deletes the machine."""
    chosen = selected_classes(classes)
    subset = " --classes " + shlex.join(chosen) if chosen else ""
    subset += f" --days {float(days)}" if days else ""
    base = f"s3://{store}/{prefix(run)}"
    return f"""#!/bin/bash
exec > /var/log/{FOLDER}.log 2>&1
set -x
export AWS_DEFAULT_REGION={REGION}
( sleep {minutes * 60}; shutdown -h now ) &
finish() {{ aws s3 cp /var/log/{FOLDER}.log {base}/logs/node_{node}.log; shutdown -h now; }}
trap finish EXIT
dnf install -y -q python3.11 python3.11-pip python3.11-devel gcc gcc-c++
python3.11 -m pip install --quiet {PACKAGES}
mkdir -p /opt/run && cd /opt/run
aws s3 cp {base}/code.tgz . && tar xzf code.tgz || exit 1
export PYTHONPATH=/opt/run OMP_NUM_THREADS=1
for s in {' '.join(str(k) for k in todo)}; do
  f=$(printf 'shard_%04d.npz' $s)
  timeout {minutes * 60} python3.11 -m experimental.rubin_dr4.make_shard --visits visits.parquet --patches patches.parquet \\
    --shard $s --shards {shards} --scale {scale} --seed {seed} --workers $(nproc --all){subset} --out $f \\
    && aws s3 cp $f {base}/shards/$f && aws s3 cp $f.json {base}/shards/$f.json
done
"""


def finished(s3, store: str, run: str) -> dict:
    """Shard name to size, for every shard already in the bucket."""
    out, token = {}, {}
    while True:
        page = s3.list_objects_v2(Bucket=store, Prefix=f"{prefix(run)}/shards/", **token)
        out.update({Path(o["Key"]).name: o["Size"] for o in page.get("Contents", []) if o["Key"].endswith(".npz")})
        if not page.get("IsTruncated"):
            return out
        token = dict(ContinuationToken=page["NextContinuationToken"])


def saved_settings(s3, store: str, run: str) -> dict | None:
    key = f"{prefix(run)}/settings.json"
    if not s3.list_objects_v2(Bucket=store, Prefix=key).get("Contents"):
        return None
    return json.loads(s3.get_object(Bucket=store, Key=key)["Body"].read())


def machines(ec2, run: str) -> list:
    """Only machines that carry both of this run's tags."""
    prefix(run)  # AWS reads * and ? in a tag filter as wildcards, so refuse them here
    r = ec2.describe_instances(Filters=[dict(Name="tag:Project", Values=[FOLDER]), dict(Name="tag:Run", Values=[run]),
                                        dict(Name="instance-state-name", Values=["pending", "running", "stopping", "stopped"])])
    return [(i["InstanceId"], i["State"]["Name"]) for g in r["Reservations"] for i in g["Instances"]]


def launch(s3, clouds, store: str, run: str, visits: str, patches: str, *, nodes: int, shards: int, scale: float, seed: int,
           minutes: int, role: str, classes=None, days=None) -> dict:
    """`clouds` is a list of (region, ec2 client, ssm client). `nodes` machines start in each, and all write to one bucket."""
    classes = selected_classes(classes)
    if not 1 <= nodes <= MAX_NODES:
        raise ValueError(f"nodes must be 1 to {MAX_NODES}")
    if not 5 <= minutes <= 120:
        raise ValueError("minutes must be 5 to 120")
    if any(machines(ec2, run) for _, ec2, _ in clouds):
        raise RuntimeError("This run already has machines")
    have, want, before = finished(s3, store, run), settings(visits, patches, shards, scale, seed, classes, days), saved_settings(s3, store, run)
    if (have or before) and before != want:
        raise ValueError("This run was made with other options or other code. Choose a new run name")
    todo = [k for k in range(shards) if shard_name(k) not in have]
    if not todo:
        return dict(launched=[], missing=0, ceiling_usd=0.0)
    s3.put_object(Bucket=store, Key=f"{prefix(run)}/settings.json", Body=json.dumps(want).encode())
    s3.put_object(Bucket=store, Key=f"{prefix(run)}/code.tgz", Body=bundle(visits, patches))
    total = min(nodes * len(clouds), len(todo))
    ids, problems = [], []
    for region, ec2, ssm in clouds:
        for _ in range(nodes):
            node = len(ids)  # counts machines that did start, so that a failed start leaves its shards to the next one
            if node >= total:
                break
            try:
                r = ec2.run_instances(
                    ImageId=ssm.get_parameter(Name=IMAGE)["Parameter"]["Value"], InstanceType=MACHINE, MinCount=1, MaxCount=1,
                    IamInstanceProfile=dict(Name=role), InstanceInitiatedShutdownBehavior="terminate", MetadataOptions=dict(HttpTokens="required"),
                    InstanceMarketOptions=dict(MarketType="spot", SpotOptions=dict(SpotInstanceType="one-time", InstanceInterruptionBehavior="terminate")),
                    BlockDeviceMappings=[dict(DeviceName="/dev/xvda", Ebs=dict(VolumeSize=16, VolumeType="gp3", DeleteOnTermination=True))],
                    TagSpecifications=[dict(ResourceType="instance", Tags=[dict(Key="Name", Value=f"{FOLDER}-{run}-{node}"),
                                                                           dict(Key="Project", Value=FOLDER), dict(Key="Run", Value=run)])],
                    UserData=user_data(store, run, node, todo[node::total], shards, scale, seed, minutes, classes, days))
            except Exception as e:  # no capacity or the spot limit in this region. The others go on
                problems.append(f"{region} {type(e).__name__}: {e}")
                break
            ids.append(r["Instances"][0]["InstanceId"])
    return dict(launched=ids, missing=len(todo), unassigned=sum(len(todo[k::total]) for k in range(len(ids), total)),
                ceiling_usd=round(len(ids) * minutes / 60 * HOURLY, 2), problem="; ".join(problems) or None)


def links(s3, store: str, run: str, hours: float = 6) -> list:
    found, plan = finished(s3, store, run), saved_settings(s3, store, run)
    if not found or (plan and len(found) < plan["shards"]):
        raise ValueError(f"Run {run} has {len(found)} finished shards of {plan['shards'] if plan else 'an unknown number'}. Launch it again to fill the gaps")
    return [dict(run=run, name=n, bytes=size, url=s3.generate_presigned_url("get_object", ExpiresIn=int(hours * 3600),
                                                                            Params=dict(Bucket=store, Key=f"{prefix(run)}/shards/{n}")))
            for n, size in sorted(found.items())]


def stop(ec2, run: str) -> list:
    ids = [i for i, _ in machines(ec2, run)]
    if ids:
        ec2.terminate_instances(InstanceIds=ids)
    return ids


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("action", choices=("launch", "status", "links", "stop"))
    a.add_argument("--run", required=True)
    a.add_argument("--visits")
    a.add_argument("--patches")
    a.add_argument("--nodes", type=int, default=4, help="machines per region")
    a.add_argument("--regions", nargs="+", default=[REGION], choices=REGIONS, help="spread the machines over these regions")
    a.add_argument("--days", type=float, help="end each light curve this long after its first detection")
    a.add_argument("--shards", type=int, default=16)
    a.add_argument("--scale", type=float, default=2.0, help="1 is about 57,000 objects")
    a.add_argument("--classes", nargs="+", help="simulate only these classes, in the given order")
    a.add_argument("--seed", type=int, default=11)
    a.add_argument("--minutes", type=int, default=45, help="each machine switches off after this long, finished or not")
    a.add_argument("--role", default=os.environ.get("BINML_V2_PROFILE", "roman-binml-v2-worker"))
    a.add_argument("--hours", type=float, default=6, help="how long the links work, unless your AWS login ends earlier")
    a.add_argument("--out", help="file for the links. Keep it private and outside the repository")
    o = a.parse_args(argv)
    import boto3

    s3 = boto3.client("s3", region_name=REGION)
    regions = REGIONS if o.action != "launch" else o.regions
    clouds = [(r, boto3.client("ec2", region_name=r), boto3.client("ssm", region_name=r)) for r in regions]
    store = bucket()
    if o.action == "launch":
        r = launch(s3, clouds, store, o.run, o.visits, o.patches, nodes=o.nodes, shards=o.shards, scale=o.scale, seed=o.seed,
                   minutes=o.minutes, role=o.role, classes=o.classes, days=o.days)
        print(json.dumps(r))
        if r.get("problem"):
            raise SystemExit(1)
    elif o.action == "status":
        have = finished(s3, store, o.run)
        print(json.dumps(dict(shards=len(have), megabytes=round(sum(have.values()) / 1e6), machines=[s for _, ec2, _ in clouds for _, s in machines(ec2, o.run)])))
    elif o.action == "links":
        found, out = links(s3, store, o.run, o.hours), Path(o.out).expanduser()
        out.touch(mode=0o600)
        out.chmod(0o600)
        out.write_text(json.dumps(found))
        print(json.dumps(dict(shards=len(found), file=str(out))))
        if boto3.Session().get_credentials().token:
            print("These links end with your AWS login, within 15 minutes after `aws login`. Start the training now.", file=sys.stderr)
    else:
        print(json.dumps(dict(stopped=sum(len(stop(ec2, o.run)) for _, ec2, _ in clouds))))


if __name__ == "__main__":
    main()
