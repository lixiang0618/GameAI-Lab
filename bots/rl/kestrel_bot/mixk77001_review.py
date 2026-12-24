"""Fixed probes. Resample seed clusters jointly across boards, seats and scores."""
from mixk76801_review import rows, root, json, product
from collections import Counter
from math import log, exp
from statistics import mean, stdev
import random
import sys

params = json.loads((root/"test76901/20.json").read_text())
train = [s for last,t,k,w,s in rows if not last and t==20]
assert len(train)==144
stats = [(mean(x),stdev(x)) for x in zip(*train)]
labels = ("critic","material","both")


def score(s):
    z = [(x-m)/sd for x,(m,sd) in zip(s,stats)]
    def linear(label,features):
        *w,b = params[label]["weights"]
        return b+sum(a*x for a,x in zip(w,features,strict=True))
    return [linear(k,x) for k,x in zip(labels,(z[:1],z[1:],z))]


def report(data):
    pairs = [(i,j,[(x>y)+.5*(x==y) for x,y in zip(a,b)])
             for i,k,w,a in data if w for j,l,v,b in data if not v and k==l]
    auc = [mean(x) for x in zip(*(p[2] for p in pairs))]
    loss = [mean(log(1+exp(-s[c] if w else s[c])) for _,_,w,s in data) for c in range(3)]
    print(labels,len(data),len(pairs),auc,loss)
    return pairs,auc,loss


old = [(0,k,w,score(s)) for last,t,k,w,s in rows if last and t==20]
_,auc,loss = report(old)
for i,key in enumerate(labels):
    assert abs(auc[i]-params[key]["auc"])<1e-9 and abs(loss[i]-params[key]["logloss"])<1e-9
if "--check" in sys.argv:
    sys.exit(0)

dst = root/"test77001"
assert "TEST_COMPLETE" in dst.with_suffix(".log").read_text()
assert len(list(dst.glob("*.json")))==192
data = []
games = []
seeds = range(77001,77033)
for i,board,seat in product(seeds,("valley","forward","open"),(1,2)):
    g = json.loads((dst/f"{i}-{board}-{seat}.json").read_text())
    assert (g["seed"],g["board"],g["seat"])==(i,board,seat)
    assert g["path"]=="mixk70001/batch2048/step3569664.pt" and g["reference"]=="control_v1/step3241984.pt"
    assert max(g["moves"])<=16384 and (g["result"]=="open")==(g["stop"]=="decisions")
    games.append(g)
    f = g["frame"]
    if f is None or g["result"]=="open":
        continue
    assert f["rounds"]==20
    s = [f["value"],*(f[k][0]-f[k][1] for k in ("hp","units"))]
    data.append((i,(board,seat),g["result"]=="win",score(s)))
for limit in (4096,8192,16384):
    print(limit,Counter(g["result"] if max(g["moves"])<=limit else "open" for g in games))
print("missing",sum(g["frame"] is None for g in games))
pairs,auc,_ = report(data)
rng = random.Random(77001)
diffs = []
for _ in range(2000):
    counts = Counter(rng.choices(seeds,k=len(seeds)))
    weights = [counts[i]*counts[j] for i,j,_ in pairs]
    total = sum(weights)
    if total:
        diffs.append([sum(w*(a[c]-a[0]) for w,(_,_,a) in zip(weights,pairs))/total for c in (1,2)])
for c,col in enumerate(zip(*diffs),1):
    x = sorted(col)
    print(labels[c],"minus critic",auc[c]-auc[0],x[int(.025*len(x))],x[int(.975*len(x))])
