from pathlib import Path
from collections import Counter
from itertools import product
import json
root=Path("outputs/kestrel/ccnu/test72401")
assert len(list(root.glob("*.json")))==96
for board,seat in product(("valley","open","forward"),(1,2)):
    c=Counter()
    for seed in range(72401,72417):
        g=json.loads((root/f"{seed}-{board}-{seat}.json").read_text())
        assert (g["seed"],g["board"],g["seat"],g["opponent"])==(seed,board,seat,"K")
        turns=g["turns"][0]
        c[g["result"]]+=1
        c["late"]+=g["decisions"]>4096
        if turns:
            c["exposed_"+g["result"]]+=1
            c["turns"]+=len(turns)
            c["offered"]+=sum(bool(e["offered"]) for e in turns.values())
            c["attacks"]+=sum(e["attacks"] for e in turns.values())
            c["hit_"+g["result"]]+=any(e["attacks"] for e in turns.values())
            c["captured"]+=g["reason"]=="hq_capture" and g["result"]=="loss"
    print(board,seat,c)
