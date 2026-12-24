"""AUC pooled over win-loss pairs within each board and seat."""
from itertools import product
from pathlib import Path
from statistics import mean
from math import isfinite
import json

import os
root = Path(os.environ.get("KESTREL_AUDIT_ROOT","outputs/kestrel/ccnu"))
assert "TEST_COMPLETE" in (root/"test76801.log").read_text()
assert len(list((root/"test76801").glob("*.json")))==240
rows = []
for batch in (75801,76201,76401,76701):
    for offset,board,seat in product(range(16 if batch==76701 else 8),("valley","forward","open"),(1,2)):
        name = f"{batch+offset}-{board}-{seat}.json"
        r = json.loads((root/"test76801"/name).read_text())
        base = json.loads((root/f"test{batch}"/name).read_text())["base"]
        assert r["trace"]==base["trace"][:len(r["trace"])]
        assert r["result"]==base["result"] in ("win","loss")
        for n,f in enumerate(r["frames"]):
            assert f["rounds"]==n and isfinite(f["value"])
            scores = (f["value"],*(f[k][0]-f[k][1] for k in ("hp","units")))
            rows.append((batch==76701,n,(board,seat),r["result"]=="win",scores))

for last,n in product((False,True),(0,5,10,15,20)):
    sample = [(k,w,s) for split,t,k,w,s in rows if split==last and t==n]
    pairs = [tuple((x>y)+.5*(x==y) for x,y in zip(a,b))
             for k,w,a in sample if w for j,v,b in sample if not v and k==j]
    auc = [round(mean(x),4) for x in zip(*pairs)]
    print(last,n,len(sample),len(pairs),auc)
    if n==0:
        # Seat two has already observed an opponent turn.
        for board in ('forward','valley','open'):
            assert len({s for k,w,s in sample if k==(board,1)})==1
