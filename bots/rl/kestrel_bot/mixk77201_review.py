"""Paired map contrasts with whole-seed bootstrap intervals."""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
import json
import random

root = Path("outputs/kestrel/ccnu/test77201")
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
assert len(list(root.glob("*.json")))==192
seeds = range(77201,77225)
boards = ("valley","open","forward","forward_open")
games = {}
for i,b,s in product(seeds,boards,(1,2)):
    g = json.loads((root/f"{i}-{b}-{s}.json").read_text())
    assert (g["seed"],g["board"],g["seat"])==(i,b,s)
    assert g["path"]=="mixk70001/batch2048/step3569664.pt" and g["reference"]=="control_v1/step3241984.pt"
    assert max(g["moves"])<=16384 and (g["result"]=="open")==(g["stop"]=="decisions")
    games[i,b,s] = g

for b in (*boards,"all"):
    group = [g for g in games.values() if b in ("all",g["board"])]
    print(b,median(g["round"] for g in group),sum(g["round"]>200 for g in group),
          Counter(g["seat"] for g in group if g["result"]=="win"))
    for limit in (4096,8192,16384):
        print(limit,Counter(g["result"] if max(g["moves"])<=limit else "open" for g in group))

def interval(name,values):
    rng = random.Random(77201)
    n = len(values)
    boot = sorted(sum(rng.choices(values,k=n))/n for _ in range(5000))
    print(name,sum(values)/n,boot[125],boot[4875])

def contrasts(i,metric):
    a,b,c,d = [sum(metric(games[i,k,s]) for s in (1,2))/2 for k in boards]
    return b-a,d-c,(d-c)-(b-a),(c+d-a-b)/2

for label,metric in (("win",lambda g:g["result"]=="win"),("round",lambda g:g["round"])):
    for name,col in zip(("dry","dry_forward","interaction","forward"),zip(*(contrasts(i,metric) for i in seeds))):
        interval((label,name),col)
