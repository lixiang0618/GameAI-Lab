"""Paired tenth-round audit and cluster bootstrap of pooled risk differences."""
from pathlib import Path
from statistics import mean, stdev
from random import Random
import sys
from early_summary import read
from phase_pairs import diff


def rate_gap(pairs):
    new, old, a, b = map(sum,zip(*pairs))
    return new/a-old/b


def report(root):
    games = read(root/"cross115001.log")
    rows = read(root/"risk115201.log")
    seeds = range(115001,115033)
    assert rows.keys() == games.keys() == {(s,p) for s in seeds for p in (1,2)}
    prior = read(root/"risk115202.log")
    ref = read(root/"phase114601.log")
    assert len(prior) == 128 and prior.keys() == ref.keys()
    assert all(r["trace"] == ref[key]["trace"][:20] for key,r in prior.items())
    rows.update(prior)
    all_risks = []
    for start in (114301,114401,115001):
        print(start)
        all_risks.extend(batch(rows,range(start,start+32)))
    print("all")
    uncertainty(all_risks)


def batch(rows,seeds):
    pairs, risks = [], []
    for s in seeds:
        values, counts = [], []
        for p in (1,2):
            r = rows[s,p]
            assert not r["over"] and len(r["trace"]) == 20
            x = r["trace"][-1]
            assert x[:2] == [10,2]
            values.append(diff(x,p))
            c, a = x[-1], r["attacks"]
            assert all(0 <= v <= w for v,w in zip(c,a))
            counts.append([c[p-1],c[2-p],a[p-1],a[2-p]])
        pairs.append(list(map(mean, zip(*values))))
        risks.append(list(map(sum, zip(*counts))))
    for name,v in zip(("buy","kill","counter","live","hp"),zip(*pairs)):
        half = 2.03951*stdev(v)/len(v)**0.5
        print(name,mean(v),mean(v)-half,mean(v)+half)
    uncertainty(risks)
    return risks


def uncertainty(risks):
    rng = Random(115201)
    samples = sorted(rate_gap(rng.choices(risks,k=len(risks))) for _ in range(10000))
    print("counter deaths new/old, attacks new/old", list(map(sum,zip(*risks))))
    print("risk gap",rate_gap(risks),samples[249],samples[9749])


if __name__ == "__main__":
    report(Path(sys.argv[1]))
