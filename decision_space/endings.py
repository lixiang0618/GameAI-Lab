"""Generate witness paths only. Use frontier.py to retain all their alternatives."""
from .resources import check, guarded_output
from collections import Counter, deque
from functools import lru_cache
from dataclasses import asdict
import csv
import json
from pathlib import Path

from .tree import choices, start, OUTPUT
from .valley import VALLEY

DOC = Path("docs/tree")


@lru_cache(None)
def distances(target):
    q = deque([target])
    result = {target: 0}
    while q:
        x,y = q.popleft()
        for pos in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            a,b = pos
            if (0 <= a < 15 and 0 <= b < 15 and pos not in result
                    and VALLEY[b][a] not in ("w","o")):
                result[pos] = result[x,y]+1
                q.append(pos)
    return result


def successors(g, mode):
    edges = choices(g)
    if not g.turn_number:
        return edges
    p = g.current_player
    own = [u for u in g.units if u.player==p]
    enemy = [(u.x,u.y) for u in g.units if u.player!=p]
    hq = (13,13) if p==1 else (1,1)
    if not own:
        return [next(e for e in edges if e.kind=="create_unit" and e.unit=="W")]
    for kind in ("seize","attack") if mode=="hq" else ("attack","seize"):
        options = [e for e in edges if e.kind==kind and (kind=="attack" or e.src==hq)]
        if options:
            first = options[0]
            return [e for e in options if e.src==first.src and e.dst==first.dst]
    moves = [e for e in edges if e.kind=="move"]
    if moves:
        src = moves[0].src
        unit = g.get_unit_at_position(*src)
        def cost(pos):
            dist = distances(hq)[pos]
            if not enemy or mode=="hq":
                return (dist,)
            lo,hi = unit.get_attack_range(VALLEY[pos[1]][pos[0]]=="m")
            def gap(t):
                r = abs(pos[0]-t[0])+abs(pos[1]-t[1])
                return 0 if lo<=r<=hi else max(1,distances(t)[pos]-hi,lo-r)
            return (min(map(gap,enemy)),dist)
        options = [e for e in moves if e.src==src]
        return [min(options,key=lambda e:cost(e.dst))]
    return [next(e for e in edges if e.kind=="end_turn")]


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    rows, counts = [], Counter()
    with guarded_output(OUTPUT/"endings.jsonl.gz") as log:
        def walk(g,parent,edge,depth,opening,mode,quiet):
            i = counts["nodes"]
            if i%512==0:
                check(OUTPUT/"endings.jsonl.gz",log.tell())
            counts["nodes"]+=1
            if opening is None and g.turn_number:
                counts["openings"]+=1
                opening = counts["openings"]
            reason = g.end_reason
            if not g.game_over and quiet >= 6:
                reason = "idle_cut"
            log.write(json.dumps([i,parent,asdict(edge) if edge else None,opening,mode,
                                  g.turn_number,g.current_player,g.winner,reason])+"\n")
            if reason:
                counts[reason]+=1
                rows.append([i,opening,mode,g.winner,reason,g.turn_number+1 if g.game_over else g.turn_number,depth])
                return
            modes = ("unit","hq") if opening and not mode else (mode,)
            for strategy in modes:
                for e in successors(g,strategy):
                    walk(e.apply(g),i,e,depth+1,opening,strategy,
                         quiet+1 if e.kind=="end_turn" else 0)
        walk(start(),None,None,0,None,None,0)
    print(counts,Counter((r[2],r[3],r[4]) for r in rows),len({r[1] for r in rows if r[3]}))
    with (OUTPUT/"endings.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["node","opening","mode","winner","reason","round","actions"])
        writer.writerows(rows)


if __name__=="__main__":
    run()
