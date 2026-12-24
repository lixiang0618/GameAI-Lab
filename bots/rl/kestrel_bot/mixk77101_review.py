"""Measure seat-specific substitution effects, clustering both seats and maps by seed."""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import random

root = Path("outputs/kestrel/ccnu")
ref = "control_v1/step3241984.pt"
mix = "mixk70001/batch2048/step3569664.pt"
reverse = {"win":"loss","loss":"win","open":"open"}
seeds = range(77001,77033)
boards = ("valley","forward","open")
rows = []
for batch,count in ((77001,192),(77101,96)):
    assert "TEST_COMPLETE" in (root/f"test{batch}.log").read_text()
    assert len(list((root/f"test{batch}").glob("*.json")))==count
for seed,board,seat in product(seeds,boards,(1,2)):
    a = json.loads((root/f"test77101/{seed}-{board}.json").read_text())
    b = json.loads((root/f"test77001/{seed}-{board}-{seat}.json").read_text())
    for g,s,p in ((a,1,ref),(b,seat,mix)):
        assert (g["seed"],g["board"],g["seat"],g["path"],g["reference"])==(seed,board,s,p,ref)
        assert max(g["moves"])<=16384 and (g["stop"]=="decisions")==(g["result"]=="open")
    rows.append((seed,board,seat,a,b))

for limit in (4096,8192,16384):
    def result(g):
        return "open" if max(g["moves"])>limit else g["result"]
    for board,seat in product(("all",*boards),(0,1,2)):
        if limit<16384 and (board!="all" or seat):
            continue
        pairs = [(i,result(a) if s==1 else reverse[result(a)],result(b))
                 for i,k,s,a,b in rows if board in ("all",k) and seat in (0,s)]
        changes = Counter((x,y) for _,x,y in pairs)
        print(limit,board,seat,Counter(x for _,x,_ in pairs),Counter(y for _,_,y in pairs))
        if limit==16384:
            delta = [sum((y=="win")-(x=="win") for i,x,y in pairs if i==seed) for seed in seeds]
            rng = random.Random(77101)
            boot = sorted(sum(rng.choices(delta,k=len(seeds)))/len(pairs) for _ in range(5000))
            print("gain,drop,CI",changes["loss","win"],changes["win","loss"],boot[125],boot[4875])
