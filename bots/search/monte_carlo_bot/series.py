"""Serial paired evaluation. Rebuild any interrupted game from its red/blue choices."""
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

import psutil
from arena import GameState, np, REV
from decision_space.valley import VALLEY
from . import MonteCarloBot, SimpleBot, actions, play

OUT = Path("outputs/mc-ten")
JOBS = [(seed,seat) for seed in (19,31,43,55,67) for seat in (1,2)]


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf8")
    os.replace(tmp,path)


def guard():
    if (psutil.virtual_memory().available < 2*1024**3
            or psutil.Process().memory_info().rss > 480_000_000
            or psutil.disk_usage(str(OUT)).free < 20*1024**3
            or sum(p.stat().st_size for p in OUT.iterdir()) > 20_000_000):
        raise RuntimeError("Resource guard stopped the batch without assigning an outcome")


def summary(rows):
    n = len(rows)
    wins = sum(r["result"]=="win" for r in rows)
    losses = sum(r["result"]=="loss" for r in rows)
    return dict(completed=n, wins=wins, losses=losses, draws=n-wins-losses,
                win_rate=wins/n if n else None, games=rows)


def game(seed,seat):
    g = GameState(np.array(VALLEY,dtype=object), num_players=2,seed=seed,max_turns=None)
    mc = MonteCarloBot(g,seat,samples=2,seed=seed)
    enemy = SimpleBot(g,3-seat,rng=Random(seed+2))
    return g,mc,enemy


def run_one(seed,seat,rows):
    path = OUT/f"{seed}-{seat}.jsonl"
    g,mc,enemy = game(seed,seat)
    history = []
    if path.exists():
        with path.open("rb+") as src:
            while line := src.readline():
                if not line.endswith(b"\n"):
                    src.truncate(src.tell()-len(line))
                    break
                history.append(json.loads(line))
    decisions = samples = missing = 0
    seconds = 0
    while not g.game_over:
        if g.current_player!=seat:
            enemy.take_turn()
            continue
        options = actions(g)
        if decisions<len(history):
            slot,n,unfinished,ties,elapsed = history[decisions]
            if n!=2*len(options):
                raise ValueError("Checkpoint legal count changed")
            if ties>1:
                mc.tie_rng.randrange(ties)
            chosen=options[slot]
        else:
            guard()
            save(OUT/"status.json",dict(pid=os.getpid(),match=len(rows)+1,seed=seed,
                 seat=seat,round=g.turn_number+1,actions=len(g.action_history),
                 decisions=decisions,simulations=samples,unfinished=missing,
                 next_candidates=len(options),search_seconds=round(seconds,3)))
            start=perf_counter()
            chosen=mc.choose_action()
            elapsed=perf_counter()-start
            n=sum(sum(c.values()) for c in mc.report.values())
            unfinished=sum(c["unfinished"] for c in mc.report.values())
            assert n==2*len(options)
            entry=[options.index(chosen),n,unfinished,len(mc.leaders),elapsed]
            with path.open("a",encoding="ascii") as log:
                log.write(json.dumps(entry)+"\n")
        play(g,chosen)
        decisions+=1
        samples+=n
        missing+=unfinished
        seconds+=elapsed
    assert decisions>=len(history) and g.end_reason!="max_turns_draw"
    outcome = "draw" if g.winner is None else "win" if g.winner==seat else "loss"
    return dict(seed=seed,seat=seat,result=outcome,reason=g.end_reason,
                final_round=g.turn_number+1,actions=len(g.action_history),
                decisions=decisions,simulations=samples,unfinished=missing,
                search_seconds=round(seconds,3))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    process=psutil.Process()
    if os.name=="nt":
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    rows=[]
    save(OUT/"config.json",dict(revision=REV,jobs=JOBS,samples=2,policy="MediumBot",
                                 opponent="SimpleBot",pid=os.getpid()))
    for seed,seat in JOBS:
        guard()
        rows.append(run_one(seed,seat,rows))
        save(OUT/"results.json",summary(rows))
        print(rows[-1],flush=True)
    save(OUT/"status.json",dict(finished=True,completed=len(rows)))


if __name__=="__main__":
    main()
