"""Paired generalization and HQ safety audit, with separate action and round limits."""
from collections import Counter
from itertools import product
from pathlib import Path
import json

import sys
replication = "--replication" in sys.argv
first = 77701 if replication else 77601
root = Path(f"outputs/kestrel/ccnu/test{first}")
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
assert len(list(root.glob("*.json")))==(288 if replication else 240)
names = ("B","K","old") if replication else ("B","K","AdvancedBot","MasterBot","old")
paths = ["mixk70001/batch2048/step3569664.pt","pair77501/batch2048/step3569664.pt"]
boards = ("valley","forward","open")
rows = []
for seed,name,b,s in product(range(first,first+(16 if replication else 8)),names,boards,(1,2)):
    r = json.loads((root/f"{seed}-{name}-{b}-{s}.json").read_text())
    assert (r["board"],r["opponent"],r["reference"])==(b,name,"control_v1/step3241984.pt")
    games = [r["games"][p] for p in paths]
    for g in games:
        assert (g["seed"],g["seat"])==(seed,s)
        g["steps"] = max(g["moves"]) if name=="old" else g["decisions"]
        assert g["steps"]<=16384 and (g["stop"]=="decisions")==(g["result"]=="open")
    rows.append((name,b,s,games))
for key in ("all","scripts",*names,*boards,1,2):
    group = [games for name,b,s,games in rows if key in ("all",name,b,s) or key=="scripts" and name!="old"]
    print(key,Counter((a["result"],b["result"]) for a,b in group))
    if key in ("scripts","old","B","K"):
        for arm in zip(*group):
            print("wins",Counter((g["seat"]) for g in arm if g["result"]=="win"),
                  "loss",Counter((g["seat"],g["reason"]) for g in arm if g["result"]=="loss"),
                  "open",*[sum(g["steps"]>n or g["result"]=="open" for g in arm) for n in (4096,8192)],
                  "over200",sum(g["round"]>200 for g in arm))
for name in ("old","scripts"):
    for board in boards:
        group = [games for n,b,s,games in rows if b==board and (n=="old")== (name=="old")]
        print(name,board,[sum(g["result"]=="win" for g in arm) for arm in zip(*group)])

from random import Random
for key in ("B_hq","K_hq","old_transfer","old_first","old_second"):
    delta = Counter()
    for name,b,s,(a,z) in rows:
        if key.endswith("_hq"):
            if name!=key[0]:
                continue
            def score(g):
                return int(g["reason"]=="hq_capture" and g["result"]=="loss")
        else:
            if name!="old" or not {"old_transfer":b!="valley","old_first":s==1,"old_second":s==2}[key]:
                continue
            def score(g):
                return int(g["result"]=="win")
        delta[a["seed"]] += score(z)-score(a)
    rng = Random(first)
    boot = sorted(sum(rng.choices(list(delta.values()),k=len(delta))) for _ in range(5000))
    print(key,"count delta and seed interval",sum(delta.values()),boot[125],boot[4875])

from statistics import median
for name in ("K","B"):
    for arm in zip(*(games for n,b,s,games in rows if n==name)):
        losses = [g for g in arm if g["reason"]=="hq_capture" and g["result"]=="loss"]
        ahead = [g for g in losses if all(g["position"][k][0]>g["position"][k][1] for k in ("units","hp"))]
        print(name,"HQ losses",len(losses),"median round",median(g["round"] for g in losses) if losses else None,
              "ahead at loss",len(ahead))
for arm in zip(*(games for n,b,s,games in rows if n=="old" and b!="valley")):
    for t in (512,2048):
        live = [(g,g["trace"][t//512]) for g in arm if len(g["trace"])>t//512]
        ahead = [g for g,f in live if all(f[k][0]>f[k][1] for k in ("units","hp"))]
        print("transfer",t,"live",len(live),"ahead",len(ahead),Counter(g["result"] for g in ahead))
