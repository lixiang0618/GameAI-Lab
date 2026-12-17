"""Monte Carlo policy search on 15x15 Valley. No opponent RNG access."""
from random import Random
from time import perf_counter
import json
from pathlib import Path
from arena import GameState, np
from decision_space.valley import VALLEY
from . import MediumBot, MonteCarloBot, utility

HERE = Path(__file__).parent


def strategy(g, player, rng, focus):
    policy = MediumBot(g, player, rng=rng)
    if focus:
        policy.UNIT_PRIORITIES = {focus:(0,"preferred")}
        policy.WARRIOR_SHARE_CAP = 2
        policy.COUNTER_TRIGGER_THRESHOLD = 100
    return policy


def duel(seed, seat, focus=None, portfolio=None, opponent_cls=MediumBot, planner=MonteCarloBot, record_open=False):
    g = GameState(np.array(VALLEY,dtype=object), num_players=2, seed=seed,max_turns=None)
    opponent = opponent_cls(g,3-seat,rng=Random(seed+1))
    us = (planner(g,seat,seed=seed+101,samples=2,portfolio=portfolio)
          if portfolio else strategy(g,seat,Random(seed+101),focus))
    bots = {seat:us,3-seat:opponent}
    t=perf_counter()
    while not g.game_over:
        bots[g.current_player].take_turn()
        if len(g.action_history)>20000 and not g.game_over:
            if record_open:
                break
            raise RuntimeError("Unresolved game; no score assigned")
    outcome = "win" if g.winner==seat else "loss" if g.winner else "draw"
    if not g.game_over:
        outcome = "open"
    return dict(seed=seed,seat=seat,outcome=outcome,reason=g.end_reason,
                final_round=g.turn_number+1,actions=len(g.action_history),
                seconds=round(perf_counter()-t,3),
                unfinished=getattr(us,"unfinished",0),simulations=getattr(us,"simulations",0),plans=dict(getattr(us,"plans",{})))


def train():
    rows=[]
    for focus in "WMCAKRSB":
        games=[duel(s,p,focus) for s in range(101,106) for p in (1,2)]
        score=sum(utility(r["outcome"],r["actions"]) for r in games)/len(games)
        rows.append(dict(focus=focus,wins=sum(r["outcome"]=="win" for r in games),score=score))
        print(rows[-1],flush=True)
    rows.sort(key=lambda r:-r["score"])
    (HERE/"policies.json").write_text(json.dumps(rows,indent=2)+"\n")


def shortlist():
    return tuple(r["focus"] for r in json.loads((HERE/"policies.json").read_text())[:3])


def evaluate():
    policies=shortlist()
    rows=[]
    for s in range(201,206):
        for p in (1,2):
            row=duel(s,p,portfolio=policies)
            control=duel(s,p,focus=policies[0])
            rows.append(dict(search=row,fixed=control))
            print(row,control["outcome"],flush=True)
    (HERE/"medium_eval.json").write_text(json.dumps(rows,indent=2)+"\n")


def validate_offline():
    focus=shortlist()[0]
    rows=[]
    for s in range(301,311):
        for p in (1,2):
            rows.append(dict(fixed=duel(s,p,focus=focus), mirror=duel(s,p)))
    for name in ("fixed","mirror"):
        games=[r[name] for r in rows]
        print(name, sum(r["outcome"]=="win" for r in games),
              sum(r["seconds"] for r in games),sum(r["final_round"] for r in games))
    (HERE/"offline_eval.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    import sys
    if "--validate" in sys.argv:
        validate_offline()
    elif "--train" in sys.argv:
        train()
    else:
        evaluate()
