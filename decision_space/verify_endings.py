"""Replay every saved edge against legal actions, then export compact adjacency data."""
import csv
import gzip
import json
from .endings import DOC, OUTPUT, start, choices


def verify():
    stack = {}
    seen = set()
    entries = []
    leaves = set()
    opening_ids = set()
    children = {}
    with gzip.open(OUTPUT/"endings.jsonl.gz","rt") as f:
        for line in f:
            i,parent,raw,op,mode,turn,seat,winner,reason = json.loads(line)
            assert i == len(entries)
            if parent is None:
                g = start()
                depth = 0
                action = "root"
            else:
                g,depth = stack[parent]
                depth += 1
                for key in ("src","dst"):
                    if raw[key]:
                        raw[key] = tuple(raw[key])
                e, = [e for e in choices(g) if vars(e)==raw]
                children.setdefault(parent,set()).add(e)
                g = e.apply(g)
                def cell(pos):
                    return chr(65+pos[0])+str(pos[1]+1) if pos else ""
                action = " ".join(filter(None,[e.kind,e.unit,cell(e.src),cell(e.dst),
                              "" if e.evade is None else ("evade" if e.evade else "hit")]))
                if e.evade is not None:
                    action += f" {e.probability:.0%}"
            assert (g.turn_number,g.current_player,g.winner,g.end_reason)==(turn,seat,winner,reason)
            assert g.game_over == bool(reason)
            if op:
                opening_ids.add(op)
            else:
                seen.add((i,len(choices(g))))
            if g.game_over:
                assert winner in (1,2) and reason in ("elimination","hq_capture")
                leaves.add(i)
            stack[i]=(g,depth)
            if len(stack)>200:
                # DFS order: retain only the current ancestral chain.
                j=i
                keep={}
                while j is not None:
                    keep[j]=stack[j]
                    j=parent if j==i else entries[j][1]
                stack=keep
            entries.append((i,parent,op,mode,depth,action,turn+1,seat,winner,reason))
    assert all(len(children[i])==n for i,n in seen)
    assert set(range(len(entries)))-children.keys()==leaves
    assert opening_ids==set(range(1,652))
    assert leaves=={int(r["node"]) for r in csv.DictReader((OUTPUT/"endings.csv").open())}
    print(len(entries),len(leaves))
    with gzip.open(OUTPUT/"verified.csv.gz","wt",newline="") as f:
        w=csv.writer(f)
        w.writerow("id parent opening mode depth action round seat winner reason".split())
        w.writerows(entries)


if __name__=="__main__":
    verify()
