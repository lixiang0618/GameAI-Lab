"""Paired seed bootstrap of frozen probe scores, retaining both seats and all turns."""
from pathlib import Path
import json
import numpy as np

rows = json.loads(Path("outputs/kestrel/ccnu/probe107601/predictions.json").read_text())
assert {r["seed"] for r in rows} == set(range(1300193,1300257))
weights = np.random.default_rng(366).multinomial(64,[1/64]*64,5000)
pos = [r for r in rows if r["distance"]==0]
neg = [r for r in rows if 0<r["distance"]<=2]
def auc(name):
    counts = np.zeros((64,64))
    wins = np.zeros_like(counts)
    for a in pos:
        for b in neg:
            key = (a["seed"]-1300193,b["seed"]-1300193)
            counts[key] += 1
            wins[key] += (a[name]>b[name])+.5*(a[name]==b[name])
    denominator = (weights@counts*weights).sum(1)
    print(name,wins.sum()/counts.sum())
    return (weights@wins*weights).sum(1)[denominator>0]/denominator[denominator>0]

ctx, local, both = map(auc, ("ctx","local","both"))
for delta in (local-ctx,both-ctx,both-local):
    print(len(delta),np.quantile(delta,[.025,.975]))
