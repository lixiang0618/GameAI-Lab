"""Run one equal-budget three-way block in a single CUDA trainer process."""
import argparse
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import torch
from . import train
from .audit import audit

ROOT=Path("outputs/kestrel")
ARMS=("control_v1","manual_v1","learned_v1")
START=5706
SEED_HASH="1a6ce5b737f3221d1899459c427e45b0217f38840ec6565597b344014583a2d6"


def copy_once(src,dst):
    if dst.exists():
        if dst.read_bytes()!=src.read_bytes():
            raise ValueError(f"Refusing to replace {dst}")
        return
    with src.open("rb") as f, dst.open("xb") as out:
        shutil.copyfileobj(f,out)


def initialize(root):
    seed=root/"finish"/"step2921472.pt"
    if hashlib.sha256(seed.read_bytes()).hexdigest()!=SEED_HASH:
        raise ValueError("Wrong seed")
    for arm in ARMS:
        d=root/arm
        d.mkdir(exist_ok=True)
        for name in ("step1815552.pt","step2921472.pt","step3241984.pt"):
            copy_once(seed.parent/name,d/name)
        copy_once(seed,d/"latest.pt")


def validate(rows,arm,first,last):
    if [r["update"] for r in rows]!=list(range(first,last+1)):
        raise ValueError("Incomplete block")
    for row in rows:
        if (row["reward_mode"]!=arm or row["steps"]!=row["update"]*512
            or not row["device"].startswith("cuda") or row["continuation_limit"]!=8192
            or not all(math.isfinite(row[k]) for k in ("loss","reward_sum"))):
            raise ValueError(f"Invalid metrics for {arm}")
    if not rows[-1]["saved"]:
        raise ValueError("Missing final save")


def block(start,end,challenge=False):
    if not START<=start<end:
        raise ValueError("Invalid block range")
    os.environ["KESTREL_STRATIFIED"]="1"
    os.environ.pop("KESTREL_ANCHOR",None)
    if challenge:
        os.environ["KESTREL_ANCHOR"]="step3241984.pt"
        print("Fixed history slot",os.environ["KESTREL_ANCHOR"],flush=True)
    for arm in ARMS:
        train.OUT=d=ROOT/arm
        latest=d/"latest.pt"
        ck=torch.load(latest,map_location="cpu",weights_only=True)
        if ck["update"]==end and (d/f"audit{end}.json").exists():
            continue
        if ck["update"]!=start or ck["steps"]!=start*512:
            raise ValueError(f"Check {arm} latest before resuming")
        copy_once(latest,d/f"step{start*512}.pt")
        print("START",arm,start,end,flush=True)
        train.run(end-start,512,lam=.995,long_duels=True,device="cuda",
                  save_every=4,champion="step1815552.pt")
        rows=[json.loads(line) for line in (d/"metrics.jsonl").read_text().splitlines()]
        rows=[r for r in rows if start<r["update"]<=end]
        validate(rows,arm,start+1,end)
        run=rows[-1]["archive"].split("/")[1]
        manifest=audit(d,run,start+1,end)
        copy_once(latest,d/f"step{end*512}.pt")
        with (d/f"audit{end}.json").open("x") as f:
            json.dump(manifest,f)
        print("VERIFIED",arm,run,len(manifest),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("start",type=int)
    parser.add_argument("ends",type=int,nargs="+")
    parser.add_argument("--init",action="store_true")
    parser.add_argument("--challenge",action="store_true",
                        help="Use the pinned strong snapshot once per ten fresh games")
    args=parser.parse_args()
    if args.init:
        initialize(ROOT)
    start=args.start
    for end in args.ends:
        block(start,end,args.challenge)
        start=end
