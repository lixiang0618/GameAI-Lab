import json,sys
from collections import Counter
from itertools import product
from pathlib import Path
first=int(sys.argv[1])
root=Path(f"outputs/kestrel/ccnu/test{first}")
assert len(list(root.glob("*.json")))==128
for board,model in product(("valley","open"),("mixk","old")):
    counts=[Counter() for _ in range(4)]
    for seed,seat in product(range(71401,71417),(1,2)):
        g=json.loads((root/f"{seed}-{board}-{model}-{seat}.json").read_text())
        assert (g["seed"],g["seat"],g["board"],g["model"],g.get("swapped",False))==(seed,seat,board,model,first==71501)
        res=g["result"] if seat==1 else dict(win="loss",loss="win",open="open")[g["result"]]
        for c,t in zip(counts,(4096,8192,200,None)):
            c["open" if t and (g["round"] if t==200 else max(g["moves"]))>t else res]+=1
    print(board,model,[tuple(c[k] for k in ("win","loss","open")) for c in counts])
