"""Compare two GAE boundaries on the same samples and same normalization groups."""
from pathlib import Path
import json
import sys
import numpy as np

continuous = "--continuous" in sys.argv
first,count = (78201,32) if continuous else (78101,64)
root = Path(f"outputs/kestrel/ccnu/test{first}")
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
assert len(list(root.glob("*.json")))==count
streams = []
for seed in range(first,first+count):
    raw = json.loads((root/f"{seed}.json").read_text())
    rows = raw if continuous else [raw]
    assert len(rows)==(8 if continuous else 1)
    age = 0
    for r in rows:
        stats = r["stats"]
        assert r.get("start_age",0)==age and len(r["terminals"])==len(stats["completed"])
        assert stats["reward_nonzero"]==len(r["terminals"])
        age += 1024-sum(g["age"] for g in stats["completed"])
        assert age==(stats["age"] if stats["cut"] else 0)
        assert r["full"][512:]==r["split"][512:]
    streams.append(rows)

def tensor(key):
    a = np.array([[r[key] for r in rows] for rows in streams],dtype=np.float64)
    assert a.shape==(count,len(streams[0]),1024) and np.isfinite(a).all()
    return a.reshape(count//4,4,-1,1024).transpose(0,2,1,3)

def normalize(x):
    return (x-x.mean((2,3),keepdims=True))/(x.std((2,3),keepdims=True)+1e-8)

a,b = tensor("full"),tensor("split")
term = np.array([[any(i>=512 for i in r["terminals"]) for r in rows] for rows in streams])
term = term.reshape(count//4,4,-1).transpose(0,2,1)
print("settlements",sum(len(r["terminals"]) for rows in streams for r in rows),"right windows",term.sum(),term.size)
for label,x,y in (("raw",a,b),("4x512",normalize(a[...,:512]),normalize(b[...,:512])),
                  ("4x1024",normalize(a),normalize(b))):
    for group,mask in (("all",np.ones_like(term)),("right terminal",term),("no right terminal",~term)):
        if not mask.any():
            continue
        u,v = x[mask][:,:512],y[mask][:,:512]
        print(label,group,"sign flips",np.sum(u*v<0),u.size,"fraction",round(np.mean(u*v<0),5),
              "MAE",round(np.abs(u-v).mean(),5),"cosine",round((u*v).sum()/np.sqrt((u*u).sum()*(v*v).sum()),5))
    if label=="4x1024":
        print("right normalized flips",np.mean(x[...,512:]*y[...,512:]<0))
