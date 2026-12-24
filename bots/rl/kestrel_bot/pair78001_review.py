"""Matched map effects in four frozen arms, resampled by whole seed."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import json

root = Path("outputs/kestrel/ccnu/test78001")
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
assert len(list(root.glob("*.json")))==64
arms = ("long65401","pair77801","mixk70001","pair77501")
paths = [f"{a}/batch2048/step3569664.pt" for a in arms]
rows = []
for i,b,s in product(range(78001,78017),("forward","open"),(1,2)):
    r = json.loads((root/f"{i}-{b}-{s}.json").read_text())
    assert (r["board"],r["reference"])==(b,"control_v1/step3241984.pt")
    games = [r["games"][p] for p in paths]
    for g in games:
        assert (g["seed"],g["seat"])==(i,s)
        assert max(g["moves"])<=16384 and g["result"] in ("win","loss")
    rows.append((i,b,s,games))

for key in ("all","forward","open",1,2):
    group = [(i,gs) for i,b,s,gs in rows if key in ("all",b,s)]
    delta = Counter()
    for i,gs in group:
        a,z,x,y = [int(g["result"]=="win") for g in gs]
        delta[i] += z-a-y+x
    rng = Random(78001)
    boot = sorted(sum(rng.choices(list(delta.values()),k=16)) for _ in range(5000))
    print(key,[sum(gs[j]["result"]=="win" for _,gs in group) for j in range(4)],
          sum(delta.values()),boot[125],boot[4875])
for arm,games in zip(arms,zip(*(gs for _,_,_,gs in rows))):
    print(arm,[sum(max(g["moves"])>n for g in games) for n in (4096,8192)],
          sum(g["round"]>200 for g in games))
    for t in (512,2048):
        frames = [(g,g["trace"][t//512]) for g in games if len(g["trace"])>t//512]
        ahead = [g for g,f in frames if all(f[k][0]>f[k][1] for k in ("units","hp"))]
        print(t,len(frames),len(ahead),sum(g["result"]=="win" for g in ahead))
