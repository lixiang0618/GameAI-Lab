"""Replay just the unfinished, paired 1v1 games under a higher decision budget."""
import argparse
import json
import os
import psutil
import torch
from .duel import load
from .evaluate import match
from .train import OUT


def cases(report,steps,limit):
    if report["steps"]!=steps or report["limit"]>=limit or report.get("count_power",0):
        raise ValueError("Expected original policy and a strictly larger limit")
    return [r for r in report["games"] if r["result"]=="open"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("report")
    p.add_argument("--limit",type=int,default=8192)
    args=p.parse_args()
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(1)
    net,steps=load(args.checkpoint)
    src=OUT/args.report
    raw=json.loads(src.read_bytes())
    out=src.with_name("extended-"+src.stem+f"-{args.limit}.json")
    rows=[]
    for old in cases(raw,steps,args.limit):
        row=match(net,old["opponent"],old["seed"],old["seat"],args.limit,raw["board"])
        prefix=row["checkpoints"][:len(old["checkpoints"])]
        if prefix!=old["checkpoints"] or row["decisions"]<=raw["limit"]:
            raise ValueError("Replay diverged before original budget")
        rows.append(row)
        print(old["round"],row["opponent"],row["seed"],row["seat"],row["result"],
              row["decisions"],row["round"],flush=True)
        out.write_text(json.dumps(dict(source=args.report,steps=steps,limit=args.limit,
                                       games=rows),indent=2))
