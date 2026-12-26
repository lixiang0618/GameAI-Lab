"""Stratify by batch and resample openings with both seats and all models."""
from random import Random
from collections import Counter
from control80701_review import ROOT, json, product


def pooled(first,opponent):
    rng = Random(first)
    totals = Counter()
    for metric in ("win","hq","budget"):
        boot = [0]*10000
        score = lambda r: {"win":r["result"]=="win",
                           "hq":r["result"]=="loss" and r["reason"]=="hq_capture",
                           "budget":r["result"]=="win" and r["decisions"]<=4096}[metric]
        for start in (first,first+100):
            delta = Counter()
            for seed,seat in product(range(start,start+32),(1,2)):
                pairs = json.loads((ROOT/f"test{start}/{seed}-{seat}.json").read_text())
                assert len(pairs)==5
                for pair in pairs.values():
                    a,b = pair["runs"]
                    assert all((r["seed"],r["seat"],r["opponent"])==(seed,seat,opponent) for r in (a,b))
                    delta[seed] += score(b)-score(a)
                    totals[metric,0] += score(a)
                    totals[metric,1] += score(b)
            for i in range(len(boot)):
                boot[i] += sum(rng.choices(list(delta.values()),k=32))
        boot.sort()
        print(opponent,metric,totals[metric,0],totals[metric,1],boot[250],boot[9749])


if __name__=="__main__":
    pooled(82301,"K")
    pooled(82701,"B")
