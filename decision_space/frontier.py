"""Merge witness paths into a trie, emitting every legal sibling at each visit."""
from .resources import check, guarded_output
import gzip
import json
from collections import Counter
from pathlib import Path
from .tree import OUTPUT, start, choices, Edge


def encode(e):
    return [e.kind,e.src,e.dst,e.unit,e.evade,e.probability]


def build():
    check(OUTPUT/"endings.jsonl.gz")
    trie = {}
    refs = {}
    with gzip.open(OUTPUT/"endings.jsonl.gz","rt") as f:
        for line in f:
            i,parent,raw,*_ = json.loads(line)
            if parent is None:
                refs[i]=trie
            else:
                for k in ("src","dst"):
                    if raw[k]:
                        raw[k]=tuple(raw[k])
                refs[i]=refs[parent].setdefault(Edge(**raw),{})
    totals=Counter()
    with guarded_output(OUTPUT/"open-frontier.jsonl.gz") as out:
        def walk(g,sub,parent,incoming,quiet):
            idx=totals["visited"]
            if idx%128==0:
                check(OUTPUT/"open-frontier.jsonl.gz",out.tell())
            totals["visited"]+=1
            status = g.end_reason if g.game_over else "idle_cut" if quiet>=6 else "expanded"
            totals[status]+=1
            alternatives=[]
            if status=="expanded":
                assert sub
                legal=set(choices(g))
                assert sub.keys()<=legal
                alternatives=[encode(e) for e in legal if e not in sub]
                alternatives.sort(key=str)
                totals["pending_edges"]+=len(alternatives)
            else:
                assert not sub
            out.write(json.dumps([idx,parent,encode(incoming) if incoming else None,
                                  status,g.winner,alternatives],separators=(",",":"))+"\n")
            for e,child in sub.items():
                walk(e.apply(g),child,idx,e,quiet+1 if e.kind=="end_turn" else 0)
        walk(start(),trie,None,None,0)
    print(totals)
    (OUTPUT/"frontier-summary.json").write_text(json.dumps(totals,indent=2)+"\n")


if __name__=="__main__":
    build()
