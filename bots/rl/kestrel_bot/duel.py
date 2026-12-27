"""Paired full-opening matches between two archived policies."""
import argparse
from collections import Counter
import json
import os
import psutil
import torch
from . import KestrelBot
from .evaluate import BOARDS
from .train import OUT, REV, check, setup, outcome, position_stats


def load(path):
    ck=torch.load(OUT/path,map_location="cpu",weights_only=True)
    if ck["rev"]!=REV:
        raise ValueError("Engine mismatch")
    net=KestrelBot(count_power=ck.get("count_power",0.))
    if "hq.weight" in ck["model"]:
        net.enable_hq()
    net.load_state_dict(ck["model"])
    return net.eval(),ck["steps"]


def duel(candidate,reference,seed,seat,limit,board,round_limit=None):
    g,_=setup(seed,seat,"self",BOARDS[board])
    torch.manual_seed(seed)
    moves=[0,0]
    trace=[]
    while not g.game_over and (round_limit is None or g.turn_number<round_limit):
        p=g.current_player
        if moves[p-1]>=limit:
            break
        if sum(moves)%512==0:
            trace.append(dict(moves=moves.copy(),**position_stats(g,seat)))
        if sum(moves)%128==0:
            check()
        (candidate if p==seat else reference).act(g)
        moves[p-1]+=1
    stop=None if g.game_over else ("rounds" if round_limit and g.turn_number>=round_limit else "decisions")
    return dict(trace=trace,stop=stop,position=position_stats(g,seat),seed=seed,seat=seat,result=outcome(g,seat),moves=moves,
                reason=g.end_reason,round=g.turn_number+1)


def completed_prefix(file,settings,schedule):
    if not file.exists():
        return []
    data=json.loads(file.read_text())
    games=data.pop("games")
    if data!=settings or [(g["seed"],g["seat"]) for g in games]!=schedule[:len(games)]:
        raise ValueError("Inconsistent paired duel prefix")
    return games


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("candidate")
    p.add_argument("reference")
    p.add_argument("--first",type=int,default=51001)
    p.add_argument("--pairs",type=int,default=2)
    p.add_argument("--limit",type=int,default=8192)
    p.add_argument("--board",choices=BOARDS,default="valley")
    p.add_argument("--round-limit",type=int)
    a=p.parse_args()
    if min(a.pairs,a.limit)<1 or (a.round_limit is not None and a.round_limit<1):
        p.error("positive pairs and limit required")
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(1)
    c,cs=load(a.candidate)
    r,rs=load(a.reference)
    path=OUT/a.candidate
    from hashlib import sha256
    key=sha256(path.read_bytes()+(OUT/a.reference).read_bytes()).hexdigest()[:12]
    report=path.parent/f"duel-{cs}-{rs}-{key}-{a.board}-{a.first}-{a.pairs}-{a.limit}.json"
    if a.round_limit:
        report=report.with_name(f"{report.stem}-rounds{a.round_limit}.json")
    schedule=[(seed,seat) for seed in range(a.first,a.first+a.pairs) for seat in (1,2)]
    partial=report.with_suffix(".partial")
    games=completed_prefix(report if report.exists() else partial,vars(a),schedule)
    from .eval_pool import ordered
    def play_one(seed,seat):
        return duel(c,r,seed,seat,a.limit,a.board,a.round_limit)
    for game in ordered(play_one,schedule[len(games):],a.first):
        games.append(game)
        tmp=report.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(**vars(a),games=games),indent=2))
        tmp.replace(partial)
        print({k:v for k,v in games[-1].items() if k!="trace"},flush=True)
    if not report.exists():
        partial.replace(report)
    print(Counter(g["result"] for g in games))
