"""Paired full-opening evaluation. Open games cannot count toward the win target."""
import argparse
from collections import Counter
import json
from time import perf_counter
import torch
from . import KestrelBot
from .train import OUT, setup, respond, outcome, check, REV


def match(net,name,seed,seat,limit):
    g,enemy=setup(seed,seat,name)
    torch.manual_seed(10*seed+seat)
    respond(g,seat,enemy)
    steps=0
    t=perf_counter()
    while not g.game_over and steps<limit:
        if steps%128==0:
            check()
        net.act(g)
        steps+=1
        respond(g,seat,enemy)
    return dict(opponent=name,seed=seed,seat=seat,result=outcome(g,seat),
                reason=g.end_reason,decisions=steps,round=g.turn_number+1,
                seconds=round(perf_counter()-t,3))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",default="latest.pt")
    parser.add_argument("--mode",choices=["dev","gate","repeat"],default="dev")
    parser.add_argument("--limit",type=int,default=512)
    args=parser.parse_args()
    torch.set_num_threads(1)
    check()
    ck=torch.load(OUT/args.checkpoint,map_location="cpu",weights_only=True)
    assert ck["rev"]==REV
    net=KestrelBot()
    net.load_state_dict(ck["model"])
    net.eval()
    dev=args.mode=="dev"
    names=["SimpleBot","MediumBot","AdvancedBot","K"] if dev else ["AdvancedBot","MasterBot","K","B"]
    first={"dev":1001,"gate":2001,"repeat":3001}[args.mode]
    pairs=2 if dev else 10
    rows=[]
    for name in names:
        for seed in range(first,first+pairs):
            for seat in (1,2):
                rows.append(match(net,name,seed,seat,args.limit))
        print(name,Counter(r["result"] for r in rows if r["opponent"]==name),flush=True)
    report=dict(mode=args.mode,steps=ck["steps"],limit=args.limit,games=rows)
    path=OUT/f'{args.mode}-{ck["steps"]}-{args.limit}.json'
    path.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
