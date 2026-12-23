from pathlib import Path
from collections import Counter
from itertools import product
import json
root=Path("outputs/kestrel/ccnu/test72501")
assert len(list(root.glob("*.json")))==384
for model in ("anchor","mixk"):
    total=Counter()
    for board,seat in product(("valley","open","forward"),(1,2)):
        c=Counter()
        for seed in range(72501,72533):
            g=json.loads((root/f"{seed}-{board}-{seat}-{model}.json").read_text())
            assert (g["seed"],g["board"],g["seat"],g["model"],g["opponent"])==(seed,board,seat,model,"K")
            c[g["result"]]+=1
            if g["turns"]:
                e=g["turns"][min(g["turns"],key=int)]
                a,b=e["before"]["units"]
                c["exposed"]+=1
                c["ahead"]+=a>b
                c["immediate"]+=bool(e["events"][0][0])
                c["offered"]+=any(v["offered"] for v in g["turns"].values())
                c["hit"]+=any(v["attacks"] for v in g["turns"].values())
                c["captured"]+=g["reason"]=="hq_capture" and g["result"]=="loss"
        print(model,board,seat,+c)
        total.update(c)
    print(total)
