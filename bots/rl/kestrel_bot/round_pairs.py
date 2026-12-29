"""Paired seat contributions and exploratory max-over-round sign flips."""
from collections import Counter
from pathlib import Path
from random import Random
import sys
from early_summary import read


def report(root):
    rows = read(root/"exchange115301.log")
    seeds = [s for a in (114301,114401,115001) for s in range(a,a+32)]
    assert set(rows) == {(s,p) for s in seeds for p in (1,2)}
    counts = Counter()
    for (s,seat), row in rows.items():
        events = Counter()
        for actor,t,_,hp,_,target,lost,dealt in row["events"]:
            for owner,mode,dead in ((actor,"counter",hp==lost),(3-actor,"direct",target==dealt)):
                if dead:
                    events[t+1,actor,owner] += 1
                    counts[s,t+1,actor,mode,owner==seat] += 1
        prev = [0,0]
        for t,p,_,deaths,*_ in row["trace"]:
            assert [events[t,p,q] for q in (1,2)] == [x-y for x,y in zip(deaths,prev)]
            prev = deaths
    curves = [[sum(counts[s,t,p,m,True]-counts[s,t,p,m,False]
                   for p in (1,2) for m in ("direct","counter")) for s in seeds]
              for t in range(1,11)]
    totals = list(map(sum,curves))
    assert totals[-1] == 29 and sum(totals) == 51
    print(totals)
    for p in (1,2):
        for m in ("direct","counter"):
            new, old = [[counts[s,10,p,m,n] for s in seeds] for n in (True,False)]
            delta = [a-b for a,b in zip(new,old)]
            print(p,m,sum(new),sum(old),[sum(delta[i:i+32]) for i in (0,32,64)])
    x = curves[-1]
    print([sum(x[i:i+32]) for i in (0,32,64)],sum(v>0 for v in x),sum(v<0 for v in x))
    rng = Random(458)
    exceed = 0
    for _ in range(10000):
        signs = rng.choices((-1,1),k=len(seeds))
        peak = max(abs(sum(a*b for a,b in zip(signs,c))) for c in curves)
        exceed += peak >= abs(totals[-1])
    print("symmetric null peak tail", (1+exceed)/10001)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
