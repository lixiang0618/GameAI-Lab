"""Cross-batch opening and conversion audit, one native control per matchup."""
import json
from itertools import product
from pathlib import Path
from statistics import median
from collections import Counter

root = Path("outputs/kestrel/ccnu")
games = []
for first in (75801,76201,76401):
    for seed,board,seat in product(range(first,first+8),("forward","valley","open"),(1,2)):
        r = json.loads((root/f"test{first}"/f"{seed}-{board}-{seat}.json").read_text())
        g = r["base"]
        assert (g["seed"],g["seat"],r["board"])==(seed,seat,board)
        assert r["reference"]=="control_v1/step3241984.pt" and r["path"]=="mixk70001/batch2048/step3569664.pt"
        assert g["result"] in ("win","loss")
        games.append(dict(g,board=board,batch=first))

for board in ("all","forward","valley","open"):
    for seat in (1,2):
        group = [g for g in games if g["seat"]==seat and board in ("all",g["board"])]
        print(board,seat,len(group),[sum(g["result"]=="win" and g["batch"]==i for g in group)
                                    for i in (75801,76201,76401)],"rounds",median(g["round"] for g in group))
        for t in (512,2048):
            status = Counter()
            for g in group:
                if len(g["trace"])<=t//512:
                    label = "ended"
                else:
                    f = g["trace"][t//512]
                    assert sum(f["moves"])==t
                    u,h = (f[k][0]-f[k][1] for k in ("units","hp"))
                    label = "ahead" if min(u,h)>0 else "behind" if max(u,h)<0 else "mixed"
                status[label,g["result"]] += 1
            print(t,[(k,status[k,"win"],status[k,"loss"]) for k in ("ahead","behind","mixed","ended")])
