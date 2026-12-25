"""Direct parent duels, keeping all games of a seed together."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import json


def interval(values):
    rng = Random(79601)
    samples = sorted(sum(rng.choices(values,k=len(values))) for _ in range(5000))
    return [round(100*n/(6*len(values)),2) for n in (sum(values),samples[125],samples[4875])]


def review(folder, short=False):
    assert "TEST_COMPLETE" in folder.with_suffix(".log").read_text()
    assert len(list(folder.glob("*.json")))==192
    wins = {}
    for t in (78301,78601):
        key = (f"credit{t}/span512" if short else f"cap79101/{t}") + "/step3569664.pt"
        totals, split, by_seed = Counter(), Counter(), Counter()
        for seed,b,s in product(range(79601,79633),("valley","forward","open"),(1,2)):
            data = json.loads((folder/f"{seed}-{b}-{s}.json").read_text())
            assert data["reference"]=="defense6412/control_v1/step3323904.pt"
            assert data["board"]==b and len(data["games"])==2
            g = data["games"][key]
            assert (g["seed"],g["seat"])==(seed,s) and max(g["moves"])<=16384
            assert g["result"] in ("win","loss","open")
            assert (g["result"]=="open")==(g["stop"]=="decisions")
            totals[g["result"]] += 1
            for n in (4096,8192):
                totals[n] += max(g["moves"])>n or g["result"]=="open"
            totals["over200"] += g["round"]>200
            won = int(g["result"]=="win")
            split[b] += won
            split[s] += won
            by_seed[seed] += won
        wins[t] = by_seed
        print(key, totals, split, interval(list(by_seed.values())))
    print("difference pp",interval([v-wins[78601][i] for i,v in wins[78301].items()]))
    return wins


if __name__=="__main__":
    root = Path("outputs/kestrel/ccnu")
    long = review(root/"test79601")
    import sys
    if "--short" in sys.argv:
        short = review(root/"test79701", True)
        for t in long:
            print(t,"long minus short pp", interval([v-short[t][i] for i,v in long[t].items()]))
        paired = [[long[t][i]-short[t][i] for i in long[78301]] for t in (78301,78601)]
        print("mean cap effect pp", interval([(a+b)/2 for a,b in zip(*paired)]))
        print("cap effect difference pp", interval([a-b for a,b in zip(*paired)]))
