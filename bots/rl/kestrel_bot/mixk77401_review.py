"""Predeclared paired replication of the seat-one self vs cross gap."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
import json

root = Path("outputs/kestrel/ccnu/test77401")
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
assert len(list(root.glob("*.json")))==192
paths = dict(m="mixk70001/batch2048/step3569664.pt",r="control_v1/step3241984.pt")
cells = ("rr","mm","mr","rm")
seeds = range(77401,77449)
games = {}
for i,c in product(seeds,cells):
    g = json.loads((root/f"{i}-{c}.json").read_text())
    assert (g["seed"],g["seat"],g["board"])==(i,1,"forward_open")
    assert (g["path"],g["reference"])==(paths[c[0]],paths[c[1]])
    assert g["result"] in ("win","loss") and max(g["moves"])<=16384
    games[i,c] = g
for c in cells:
    group = [games[i,c] for i in seeds]
    print(c,Counter(g["result"] for g in group),[sum(max(g["moves"])>n for g in group) for n in (4096,8192)],sum(g["round"]>200 for g in group))
gap = [sum((1 if c[0]==c[1] else -1)*(games[i,c]["result"]=="win") for c in cells)/2 for i in seeds]
rng = Random(77401)
boot = sorted(mean(rng.choices(gap,k=len(gap))) for _ in range(5000))
print(mean(gap),boot[125],boot[4875])
