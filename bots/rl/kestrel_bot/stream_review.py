"""Verify stream training and paired frozen evaluations from local archives."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from paired_review import ROOT, reports, summarize, paired_tempo


def audit(width, arm="streams6492"):
    versions = [3241984,1815552,3241984,3323904] if arm=="mixed6492" else [3241984]*4
    root = ROOT / arm / f"batch{width*512}"
    hashes = json.loads((root/"audit.json").read_bytes())
    rows = list(map(json.loads, (root/"metrics.jsonl").read_text().splitlines()))
    if len(rows) != 80//width or len(hashes) != len(rows):
        raise ValueError("Incomplete history")
    ages = [0]*4
    outcomes = Counter()
    for i,row in enumerate(rows):
        step = 3323904+(i+1)*512*width
        path = root/"league"/f"step{step}.pt"
        if (row["steps"] != step or row["block"] != i*width//4 or row["first"] != i*width%4
                or row["width"] != width or len(row["lanes"]) != width
                or row["device"] != "cuda:0" or not math.isfinite(row["loss"])
                or sha256(path.read_bytes()).hexdigest() != hashes[path.name]):
            raise ValueError(step)
        for j,r in enumerate(row["lanes"],row["first"]):
            games = r["completed"]
            reward = sum({"win":2,"loss":-2,"draw":-1,"open":-1}[g["result"]] for g in games)
            if (r["continued"] != bool(ages[j]) or reward != r["reward_sum"]
                    or len(games) != r["reward_nonzero"] or any(g["version"] != f"step{versions[j]}.pt" for g in [r,*games])
                    or r["gae_lambda"] != .995 or r["reward_mode"] != "control_v1"):
                raise ValueError((step,j))
            ages[j] += 512-sum(g["age"] for g in games)
            if ages[j] != (r["age"] if r["cut"] else 0):
                raise ValueError("Lost continuation")
            outcomes.update(g["result"] for g in games)
    if (root/"latest.pt").read_bytes() != (root/"step3364864.pt").read_bytes():
        raise ValueError("Wrong final checkpoint")
    print(width,outcomes,ages,{k:round(sum(r[k] for r in rows),2)
                               for k in ("sample_s","update_s","save_s")})


def duel(batch, reference, first, arm="streams6492"):
    ck = f"{arm}/batch{batch}/step3364864.pt"
    f, = (ROOT/ck).parent.glob(f"duel-*-{first}-4-8192.json")
    d = json.loads(f.read_bytes())
    games = d["games"]
    if (d["candidate"] != ck or d["reference"] != reference or d["limit"] != 8192
            or d["board"] != "valley" or d["round_limit"] is not None
            or [(g["seed"],g["seat"]) for g in games] != list(product(range(first, first+4),(1,2)))):
        raise ValueError(f)
    print(first,arm,batch,Counter(g["result"] for g in games),
          sum(g["position"]["rounds"]>200 for g in games),
          [g["position"] for g in games if g["result"]=="open"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--first",type=int,default=60201)
    p.add_argument("--mixed",action="store_true")
    args = p.parse_args()
    first = args.first
    arms = [("streams6492",4 if args.mixed else 1),
            ("mixed6492" if args.mixed else "streams6492",4)]
    for arm,width in arms:
        audit(width,arm)
        duel(width*512,"control_v1/step3241984.pt",first+100,arm)
    duel(2048,f"streams6492/batch{512*arms[0][1]}/step3364864.pt",first,arms[1][0])
    a,b = (reports(arm,first+200,3364864,f"batch{w*512}") for arm,w in arms)
    for k in a:
        print(k,summarize(a[k]),summarize(b[k]),paired_tempo(a[k],b[k]))
