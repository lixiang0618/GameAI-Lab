from pathlib import Path
import json
from collections import Counter
root=Path("outputs/kestrel/ccnu")
for board in ("B","valley","open","forward"):
    c=Counter()
    for seed in ((71903,71904,71908,71909,71912,71915) if board=="B" else range(72301,72309)):
        g=json.loads((root/f"test72301/{seed}-{board}.json").read_text())
        assert (g["seed"],g["board"])==(seed,board)
        if board=="B":
            assert g["digest"]==json.loads((root/f"test71901/{seed}-2-B-base.json").read_text())["digest"]
        else:
            assert len(g["turns"])==2
            c[g["reason"]]+=1
        c["exposed"]+=any(g["turns"])
        for side in g["turns"]:
            for e in side.values():
                c["turns"]+=1
                c["offered"]+=bool(e["offered"])
                c["attacks"]+=e["attacks"]
                ev=e["events"]
                for i,(targets,u,k,s,d,h) in enumerate(ev):
                    if k=="move" and u in targets:
                        later=[x for x in ev[i+1:] if x[1]==u]
                        c[(g["result"] if board=="B" else "both",tuple((x[2],x[4]==h) for x in later))]+=1
    print(board,c)
