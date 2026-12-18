"""Paired full-opening evaluation. Open games cannot count toward the win target."""
import argparse
import os
import psutil
from collections import Counter
import json
from time import perf_counter
import torch
from . import KestrelBot, KINDS, TYPES
from decision_space.valley import VALLEY
from .train import MIRROR, OUT, setup, respond, outcome, check, REV
from .train import position_stats
from .potentials import features


class TurnCoverage:
    """Count each kind once per completed own turn, ignoring budget cuts."""
    def __init__(self):
        self.available=set()
        self.selected=set()
        self.offered=Counter()
        self.taken=Counter()

    def record(self,options,kind,finished):
        self.available.update(options)
        self.selected.add(kind)
        if finished:
            self.offered.update(self.available)
            self.taken.update(self.selected)
            self.available.clear()
            self.selected.clear()


def approach(board,src,dst):
    """Signed reduction in nearest-enemy Manhattan distance before a move."""
    enemies=(board[20]<0).nonzero().tolist()
    if not enemies:
        return None
    def distance(i):
        y,x=divmod(i,15)
        return min(abs(y-r)+abs(x-c) for r,c in enemies)
    return distance(src)-distance(dst)


def captured_tile(g,seat,src):
    # Seize is legal only on a non-owned tile. Inspect before enemy response.
    i=src if seat==1 else 224-src
    tile=g.grid.get_tile(i%15,i//15)
    return tile.type if tile.player==seat else None


def forward_board():
    """Move both production buildings per side without changing terrain counts."""
    board=[row[:] for row in VALLEY]
    for x,y,dx,dy in ((2,1,5,2),(1,2,3,5)):
        for rotate in (False,True):
            a,b,c,d=(14-x,14-y,14-dx,14-dy) if rotate else (x,y,dx,dy)
            board[b][a],board[d][c]=board[d][c],board[b][a]
    return board


BOARDS={
    "forward":forward_board(),
    "valley":VALLEY,
    "mirror":MIRROR,
    "rotate":[list(row) for row in zip(*VALLEY[::-1])],
    "open":[["p" if tile=="w" else tile for tile in row] for row in VALLEY],
}


def match(net,name,seed,seat,limit,board="valley",round_limit=None):
    g,enemy=setup(seed,seat,name,BOARDS[board])
    torch.manual_seed(10*seed+seat)
    respond(g,seat,enemy)
    steps=0
    taken,offered,first,units=Counter(),Counter(),{},Counter()
    captures=Counter()
    movement={"before4096":Counter(),"after4096":Counter()}
    checkpoints=[]
    potential_samples=[]
    coverage=TurnCoverage()
    t=perf_counter()
    while not g.game_over and steps<limit and (round_limit is None or g.turn_number<round_limit):
        if steps%128==0:
            check()
            potential_samples.append(dict(step=steps,features=features(g,seat),
                                          **position_stats(g,seat)))
        if steps%512==0:
            checkpoints.append(dict(step=steps,round=g.turn_number+1,
                own=sum(u.player==seat for u in g.units),
                enemy=sum(u.player!=seat for u in g.units),
                attacks=taken["attack"],opportunities=offered["attack"]))
        state,slot,_,_=net.act(g)
        indices=state[2]
        kind=KINDS[indices[slot,0]]
        first.setdefault(kind, steps+1)
        taken[kind]+=1
        if kind=="move":
            delta=approach(state[0],*indices[slot,2:4].tolist())
            movement["before4096" if steps<4096 else "after4096"][
                "no_enemy" if delta is None else str(delta)]+=1
        options={KINDS[i] for i in set(indices[:,0].tolist())}
        offered.update(options)
        coverage.record(options,kind,g.game_over or g.current_player!=seat)
        if kind=="seize":
            tile=captured_tile(g,seat,int(indices[slot,2]))
            if tile:
                captures[tile]+=1
        if kind=="create_unit":
            units[TYPES[indices[slot,1]]]+=1
        steps+=1
        # Seat 2 ending its turn completes the round. Do not let seat 1
        # play the next round before recording a budget stop.
        if round_limit is None or g.turn_number<round_limit:
            respond(g,seat,enemy)
    stop=None if g.game_over else ("rounds" if round_limit is not None and
                                    g.turn_number>=round_limit else "decisions")
    return dict(stop=stop,completed_rounds=g.turn_number,checkpoints=checkpoints,opponent=name,seed=seed,seat=seat,result=outcome(g,seat),
                position=position_stats(g,seat),potential_samples=potential_samples,
                movement=movement,taken=dict(taken),offered=dict(offered),first=first,units=dict(units),
                captures=dict(captures),turns_taken=dict(coverage.taken),turns_offered=dict(coverage.offered),
                reason=g.end_reason,decisions=steps,round=g.turn_number+1,
                seconds=round(perf_counter()-t,3))


def gate_passed(rows,first):
    """Validate one balanced batch. Both independent batches must pass."""
    names=("AdvancedBot","MasterBot","K","B")
    expected={(name,seed,seat) for name in names for seed in range(first,first+10)
              for seat in (1,2)}
    keys={(r["opponent"],r["seed"],r["seat"]) for r in rows}
    counts=Counter(r["result"] for r in rows)
    if len(rows)!=80 or keys!=expected or set(counts)-{"win","loss","draw","open"}:
        raise ValueError("Invalid gate batch")
    wins=Counter(r["opponent"] for r in rows if r["result"]=="win")
    return counts["win"]>=56 and counts["open"]<=4 and min(wins[n] for n in names)>=12


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",default="latest.pt")
    parser.add_argument("--mode",choices=["dev","gate","repeat","report","confirm","transfer","knight","progress"],default="dev")
    parser.add_argument("--limit",type=int,default=512)
    parser.add_argument("--count-power",type=float,default=None)
    parser.add_argument("--batch",type=int,choices=range(100),metavar="0..99",default=0)
    parser.add_argument("--board",choices=BOARDS,default="valley")
    parser.add_argument("--round-limit",type=int)
    args=parser.parse_args()
    if args.round_limit is not None and (args.round_limit<1 or args.mode in ("gate","repeat")):
        parser.error("Use a positive round limit outside acceptance tests")
    if args.batch and args.mode not in ("gate","repeat"):
        parser.error("--batch only applies to gate/repeat")
    torch.set_num_threads(1)
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    check()
    ck=torch.load(OUT/args.checkpoint,map_location="cpu",weights_only=True)
    assert ck["rev"]==REV
    power=ck.get("count_power",0.) if args.count_power is None else args.count_power
    net=KestrelBot(count_power=power)
    net.load_state_dict(ck["model"])
    net.eval()
    dev=args.mode=="dev"
    names=["SimpleBot","MediumBot","AdvancedBot","K"] if dev else ["AdvancedBot","MasterBot","K","B"]
    first={"dev":1001,"gate":2001,"repeat":3001,"report":41001,"confirm":42001,"transfer":43001,"knight":1001,"progress":54001}[args.mode]
    first+=10*args.batch
    pairs=2 if dev else 10
    if args.mode in ("report","confirm"):
        names=["RandomBot","SimpleBot","MediumBot","AdvancedBot","MasterBot","K","B"]
        pairs=2
    if args.mode=="progress":
        names=["AdvancedBot","MasterBot"]
        pairs=4
    if args.mode=="knight":
        names=["K"]
        pairs=2
    if args.mode=="transfer":
        names=["MasterBot","B"]
        pairs=2
    rows=[]
    for name in names:
        for seed in range(first,first+pairs):
            for seat in (1,2):
                rows.append(match(net,name,seed,seat,args.limit,args.board,args.round_limit))
        print(name,Counter(r["result"] for r in rows if r["opponent"]==name),flush=True)
    report=dict(round_limit=args.round_limit,board=args.board,mode=args.mode,count_power=power,steps=ck["steps"],limit=args.limit,games=rows)
    path=(OUT/args.checkpoint).parent/f'{args.mode}-{ck["steps"]}-{args.limit}.json'
    if args.mode in ("gate","repeat"):
        report["first_seed"]=first
        report["passed"]=args.limit==4096 and gate_passed(rows,first)
        print("Batch passed:",report["passed"])
        if args.batch:
            path=path.with_name(f"{path.stem}-batch{args.batch}.json")
    if args.round_limit:
        path=path.with_name(f"{path.stem}-rounds{args.round_limit}")
    if args.board!="valley":
        path=path.with_name(f"{path.stem}-{args.board}.json")
    if power:
        path=path.with_name(f"{path.stem}-power{power:g}.json")
    path.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
