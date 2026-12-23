from pathlib import Path
from collections import Counter
from itertools import product
from statistics import median
import json
import sys
first=int(sys.argv[1]) if len(sys.argv)>1 else 72601
root=Path(f"outputs/kestrel/ccnu/test{first}")
assert len(list(root.glob("*.json")))==384
for model in ("anchor","mixk"):
    for radius,guard in [(1,-1),(2,-1),(3,-1),(4,-1),(4,2)]:
        c=Counter()
        leads=[]
        for seed,board,seat in product(range(first,first+32),("valley","open","forward"),(1,2)):
            g=json.loads((root/f"{seed}-{board}-{seat}-{model}.json").read_text())
            assert (g["seed"],g["board"],g["seat"],g["model"],g["opponent"])==(seed,board,seat,model,"K")
            hit=min(map(int,g["turns"]),default=None)
            warn=min((int(t) for t,(own,d,_) in g["proximity"].items()
                      if own>guard and 1<=d<=radius and (hit is None or int(t)<hit)),default=None)
            c["exposed"]+=hit is not None
            c["alarm"]+=warn is not None
            if warn is not None and g['proximity'][str(warn)][2] < 256:
                c['prefix'] += 1
                c['prefix_hit'] += hit is not None
            if warn is not None and hit is not None:
                leads.append(hit-warn)
            if warn is not None and hit is None:
                c["no_event"]+=1
                c["unresolved"]+=g["result"]=="open"
            if g["reason"]=="hq_capture" and g["result"]=="loss":
                c["lost"]+=1
                c["warn_lost"]+=warn is not None
        print(model,radius,guard,c,len(leads),median(leads) if leads else None)
