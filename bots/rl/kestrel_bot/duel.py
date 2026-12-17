"""Paired full-opening matches between two archived policies."""
import argparse
from collections import Counter
import json
import os
import psutil
import torch
from . import KestrelBot
from .evaluate import BOARDS
from .train import OUT, REV, check, setup, outcome


def load(path):
    ck=torch.load(OUT/path,map_location="cpu",weights_only=True)
    if ck["rev"]!=REV:
        raise ValueError("Engine mismatch")
    net=KestrelBot(count_power=ck.get("count_power",0.))
    net.load_state_dict(ck["model"])
    return net.eval(),ck["steps"]


def duel(candidate,reference,seed,seat,limit,board):
    g,_=setup(seed,seat,"self",BOARDS[board])
    torch.manual_seed(seed)
    moves=[0,0]
    while not g.game_over:
        p=g.current_player
        if moves[p-1]>=limit:
            break
        if sum(moves)%128==0:
            check()
        (candidate if p==seat else reference).act(g)
        moves[p-1]+=1
    return dict(seed=seed,seat=seat,result=outcome(g,seat),moves=moves,
                reason=g.end_reason,round=g.turn_number+1)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("candidate")
    p.add_argument("reference")
    p.add_argument("--first",type=int,default=51001)
    p.add_argument("--pairs",type=int,default=2)
    p.add_argument("--limit",type=int,default=4096)
    p.add_argument("--board",choices=BOARDS,default="valley")
    a=p.parse_args()
    if min(a.pairs,a.limit)<1:
        p.error("positive pairs and limit required")
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(1)
    c,cs=load(a.candidate)
    r,rs=load(a.reference)
    games=[]
    for seed in range(a.first,a.first+a.pairs):
        for seat in (1,2):
            games.append(duel(c,r,seed,seat,a.limit,a.board))
            print(games[-1],flush=True)
    print(Counter(g["result"] for g in games))
    path=OUT/a.candidate
    from hashlib import sha256
    key=sha256(path.read_bytes()+(OUT/a.reference).read_bytes()).hexdigest()[:12]
    report=path.parent/f"duel-{cs}-{rs}-{key}-{a.board}-{a.first}-{a.pairs}-{a.limit}.json"
    report.write_text(json.dumps(dict(**vars(a),games=games),indent=2))
