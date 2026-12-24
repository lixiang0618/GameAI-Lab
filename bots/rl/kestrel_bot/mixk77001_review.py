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
pairs,auc,loss = report(data)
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

# Exploratory calibration check, separate from the primary ranking comparison.
for board in ("valley","forward","open"):
    subset = [g for g in games if g["board"]==board]
    print(board,Counter(g["result"] for g in subset),
          "after round 200",sum(g["round"]>200 for g in subset))
    report([r for r in data if r[1][0]==board])
rng = random.Random(77001)
for c in (1,2):
    delta = {}
    for seed in seeds:
        delta[seed] = [log(1+exp(-a[c] if w else a[c]))-log(1+exp(-a[0] if w else a[0]))
                       for i,_,w,a in data if i==seed]
    samples = sorted(mean(x for seed in rng.choices(seeds,k=len(seeds)) for x in delta[seed])
                     for _ in range(2000))
    print(labels[c],"logloss difference",loss[c]-loss[0],samples[50],samples[1950])

# Is the map gap consistent across independent native batches?
for batch in (75801,76201,76401,76701,77001):
    by_seed = {}
    for fn in (root/f"test{batch}").glob("*.json"):
        seed,board,seat = fn.stem.split("-")
        raw = json.loads(fn.read_text())
        assert raw["reference"]=="control_v1/step3241984.pt"
        assert raw["path"]=="mixk70001/batch2048/step3569664.pt"
        g = raw.get("base",raw)
        assert g["result"] in ("win","loss")
        by_seed.setdefault(seed,{})[board,seat] = int(g["result"]=="win")
    assert all(len(v)==6 for v in by_seed.values())
    print(batch,len(by_seed),{b:[sum(v[b,s] for v in by_seed.values()) for s in ("1","2")]
                              for b in ("valley","forward","open")})
