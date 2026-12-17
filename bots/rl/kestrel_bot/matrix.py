"""Build a sparse head-to-head matrix from paired frozen-policy evaluations."""
from collections import Counter, defaultdict
import json
from pathlib import Path


def matrix(reports,board="valley",limit=4096,round_limit=None):
    seen={}
    scores=defaultdict(Counter)
    reverse={"win":"loss","loss":"win","draw":"draw","open":"open"}
    for r in reports:
        if r["board"]!=board or r["limit"]!=limit or r.get("round_limit")!=round_limit:
            continue
        a,b=r["candidate"],r["reference"]
        if a==b:
            raise ValueError("Expected distinct snapshots")
        expected={(i,s) for i in range(r["first"],r["first"]+r["pairs"]) for s in (1,2)}
        if len(r["games"])!=len(expected) or {(g["seed"],g["seat"]) for g in r["games"]}!=expected:
            raise ValueError("Incomplete seat pairing")
        for g in r["games"]:
            result=g["result"]
            key=(a,b,g["seed"]) if g["seat"]==1 else (b,a,g["seed"])
            first=result if g["seat"]==1 else reverse[result]
            if key in seen:
                if seen[key]!=first:
                    raise ValueError("Conflicting result for identical seat and seed")
                continue
            seen[key]=first
            scores[a,b][result]+=1
            scores[b,a][reverse[result]]+=1
    return scores


if __name__=="__main__":
    import argparse
    import csv
    import sys
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--board",default="valley")
    p.add_argument("--limit",type=int,default=4096)
    p.add_argument("--round-limit",type=int)
    a=p.parse_args()
    scores=matrix((json.loads(f.read_bytes()) for f in a.root.rglob("duel-*.json")),
                  a.board,a.limit,a.round_limit)
    names=sorted({x for x,y in scores})
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["W/D/L/Open"]+names)
    for x in names:
        writer.writerow([x]+["/".join(str(scores[x,y][k]) for k in ("win","draw","loss","open"))
                             if (x,y) in scores else "" for y in names])
