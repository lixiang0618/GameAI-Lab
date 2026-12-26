"""Paired opening-cluster bootstrap retaining both seats and all checkpoints."""
from collections import Counter
from random import Random
from control80701_review import ROOT, json, product
import sys


def review(first):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==64
    opponent = "B" if first in (82701,82801) else "K"
    seats, models, events, delta = Counter(),Counter(),Counter(),Counter()
    safety = Counter()
    paths = None
    for seed,seat in product(range(first,first+32),(1,2)):
        pairs = json.loads((root/f"{seed}-{seat}.json").read_text())
        paths = paths or set(pairs)
        assert set(pairs)==paths and len(paths)==5
        for path,p in pairs.items():
            a,b = p["runs"]
            assert all((r["seed"],r["seat"],r["opponent"])==(seed,seat,opponent) for r in (a,b))
            changed = bool(p["event"] and p["event"]["changed"])
            if not changed:
                assert all(v==b[k] for k,v in a.items() if k!="seconds")
            hq = tuple(r["result"]=="loss" and r["reason"]=="hq_capture" for r in (a,b))
            safety[seat,"before"] += hq[0]
            safety[seat,"after"] += hq[1]
            safety[seat,"new"] += not hq[0] and hq[1]
            safety[seat,"trigger"] += bool(p["event"])
            safety[seat,"changed"] += changed
            events[bool(p["event"]),changed] += 1
            seats[seat,a["result"],b["result"]] += 1
            diff = (b["result"]=="win")-(a["result"]=="win")
            models[path] += diff
            delta[seed] += diff
    rng = Random(first)
    boot = sorted(sum(rng.choices(list(delta.values()),k=32)) for _ in range(10000))
    print(safety)
    print(events,seats,models,sum(delta.values()),boot[250],boot[9749])


if __name__=="__main__":
    review(int(sys.argv[1]) if len(sys.argv)>1 else 82301)
