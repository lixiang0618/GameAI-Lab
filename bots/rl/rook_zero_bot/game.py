"""Small, resumable self-play pilot. All game workers run on CCNU."""
from collections import Counter
from pathlib import Path
from random import Random
import sys
import json
import time
import torch
from bots.rl.kestrel_bot.speed_trial import ROOT, load, train
from . import turn,search

OUT = Path("outputs/rook_zero/r1")
PARENT = ROOT+"step3241984.pt"


@torch.no_grad()
def run(seed,seat=0):
    torch.set_num_threads(1)
    net,step = load(PARENT)
    assert step == 3241984
    parent = net
    if seat:
        net,_ = load(PARENT)
        net.load_state_dict(torch.load(OUT/"model.pt",map_location="cpu",weights_only=True)["model"])
    g,_ = train.setup(seed,1,"self")
    stats = Counter()
    rng = {p:Random(seed*10+p) for p in (1,2)}
    data, sample = [],Random(seed)
    moves = [0,0]
    def record(state,i,p):
        n = sum(moves)+current[0]
        current[0] += 1
        j = n if n < 384 else sample.randrange(n+1)
        if j < 384:
            item = (state,i,p)
            if j == n:
                data.append(item)
            else:
                data[j] = item
    start = time.monotonic()
    while not g.game_over and max(moves)<8192:
        p = g.current_player
        active = not seat or p == seat
        plan = search(net,g,rng[p],stats) if active else rng[p].getrandbits(64)
        current = [0]
        moves[p-1] += turn(net if active else parent,g,plan,None if seat else record,
                           8192-moves[p-1])
        if stats["roots"] % 50 == 0 and active:
            print(seed,seat,g.turn_number,moves,dict(stats),round(time.monotonic()-start),flush=True)
    result = train.outcome(g,seat or 1)
    row = dict(seed=seed,seat=seat,result=result,winner=g.winner,moves=moves,
               rounds=g.turn_number,stats=dict(stats),seconds=round(time.monotonic()-start,2))
    if not seat and result != "open":
        assert len(data) == min(sum(moves),384)
        tmp = OUT/f"{seed}.tmp"
        torch.save(dict(row=row,data=data),tmp)
        tmp.replace(OUT/f"{seed}.pt")
    print(json.dumps(row),flush=True)


if __name__ == "__main__":
    run(*map(int,sys.argv[1:]))
