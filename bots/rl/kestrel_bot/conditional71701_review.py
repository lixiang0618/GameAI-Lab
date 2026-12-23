from collections import Counter
from itertools import product
from pathlib import Path
import json
import sys

partial = "--partial" in sys.argv
first = 71801 if "71801" in sys.argv else 71701
root = Path("outputs/kestrel/ccnu") / (f"part{first}" if partial else "") / f"test{first}"
arms = ("base","cool","conditional")
groups = []
for seed, board, seat in product(range(first,first+16), ("valley","open"), (1,2)):
    paths = [root / f"{seed}-{board}-{seat}-{arm}.json" for arm in arms]
    if partial and not all(p.exists() for p in paths):
        continue
    rows = [json.loads(p.read_text()) for p in paths]
    base,cool,cond = rows
    snap = base["snapshot"]
    for arm,g in zip(arms,rows):
        assert (g["seed"],g["board"],g["seat"],g["arm"]) == (seed,board,seat,arm)
        assert g["snapshot"] == snap
        assert g["path"] == "mixk70001/batch2048/step3569664.pt"
        assert g["old"] == "control_v1/step3241984.pt"
    active = snap is not None and snap["units"][0] >= 2*max(1,snap["units"][1])
    assert [g["temperature"] for g in rows] == [1.,.85 if snap else 1.,.85 if active else 1.]
    for g in ([cool if active else base] if snap else [cool,base]):
        assert all(g[k]==cond[k] for k in ("digest","moves","result","round","reason"))
    groups.append(rows)
assert groups and (partial or len(list(root.glob("*.json")))==192)
print("triples",len(groups),"active",sum(c["temperature"]<1 for a,b,c in groups))
for board,seat in [(None,None),*product(("valley","open"),(1,2))]:
    selected = [r for r in groups if not board or (r[0]["board"],r[0]["seat"])==(board,seat)]
    for arm,games in zip(arms,zip(*selected)):
        stats=[]
        for t in (4096,8192,200,None):
            c=Counter("open" if t and (g["round"] if t==200 else max(g["moves"]))>t else g["result"] for g in games)
            stats.append(tuple(c[k] for k in ("win","loss","open")))
        print(board,seat,arm,stats)

for seat in (1,2):
    pairs=[(a,c) for a,b,c in groups if a["seat"]==seat and c["temperature"]<1]
    print(seat,len(pairs),Counter((max(a["moves"])>4096,max(c["moves"])>4096) for a,c in pairs),
          Counter((a["result"],c["result"]) for a,c in pairs))
