"""Reconstruct the actual game from selected actions and the seeded Beginner."""
import ast
from collections import Counter
import csv
import json
from pathlib import Path
from random import Random

from decision_space.tree import start, Edge
from .match import tie_order
from . import SimpleBot, play, actions


def verify(directory=Path("outputs/mc-beginner-forward")):
    g = start()
    enemy = SimpleBot(g,2,rng=Random(21))
    counts = Counter()
    seconds = 0
    first_attack = None
    with (directory/"steps.csv").open() as f:
        for r in csv.DictReader(f):
            if g.current_player == 2:
                enemy.take_turn()
            assert not g.game_over and g.current_player == 1
            assert int(r["round"]) == g.turn_number+1
            edge = Edge(r["action"],ast.literal_eval(r["src"] or "None"),
                        ast.literal_eval(r["dst"] or "None"),r["unit"] or None)
            legal = actions(g)
            assert edge in legal and len(legal)==int(r["legal"])
            preferred = min(legal,key=tie_order(g))
            if preferred != edge:
                print("changed",r["round"],preferred,edge)
            play(g,edge)
            counts[edge.kind]+=1
            counts["decisions"]+=1
            for key in ("samples","unfinished"):
                counts[key]+=int(r[key])
            counts["first_only"]+=int(r["samples"]=="2" and len(legal)>1)
            seconds+=float(r["seconds"])
            if not first_attack and edge.kind=="attack":
                first_attack=r["round"]
    if not g.game_over and g.current_player==2:
        enemy.take_turn()
    print(counts,round(seconds,3),first_attack,g.turn_number+1,g.winner,g.end_reason,
          len(g.action_history),Counter(a["type"] for a in g.action_history))
    print([(p,len([u for u in g.units if u.player==p]),g.player_gold[p]) for p in (1,2)])
    print([(t.x,t.y,t.health,t.player) for t in (g.grid.get_tile(1,1),g.grid.get_tile(13,13))])
    path=directory/"game.json"
    if path.exists():
        saved=json.loads(path.read_text(encoding="utf8"))
        assert g.game_over and g.winner==saved["game_info"]["winner"]
        assert g.end_reason==saved["game_info"]["end_reason"]
        assert len(g.action_history)==len(saved["actions"])
        for a,b in zip(g.action_history,saved["actions"]):
            a.pop("timestamp",None)
            b.pop("timestamp",None)
            assert json.loads(json.dumps(a))==b
        print("verified")


def control():
    g = start()
    opponent = SimpleBot(g,2,rng=Random(21))
    while not g.game_over:
        if g.current_player == 2:
            opponent.take_turn()
        else:
            play(g,min(actions(g),key=tie_order(g)))
    print("order only",g.winner,g.end_reason,g.turn_number+1,len(g.action_history))


if __name__=="__main__":
    verify()
    control()
