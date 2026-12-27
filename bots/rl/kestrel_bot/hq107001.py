"""Terminal HQ losses on both frozen D359 development batches."""
from pathlib import Path
from statistics import median
import json

ROOT = Path("outputs/kestrel/ccnu")


def losses(first, offset, opponent):
    out = {}
    for seed in range(first, first+32):
        for seat in (1, 2):
            path = ROOT/f"test{first+offset}"/f"{seed}-{opponent}-{seat}.json"
            row = json.loads(path.read_text())
            g = row["game"]
            assert (row["opponent"], g["seed"], g["seat"]) == (opponent, seed, seat)
            if g["result"] == "loss":
                assert g["reason"] == "hq_capture"
                out[seed, seat] = g
    return out


def describe(label, games):
    p = [g["position"] for g in games.values()]
    if not p:
        return
    rounds = [x["rounds"] for x in p]
    print(label, len(p), "rounds", min(rounds), median(rounds), max(rounds),
          "steps", median(g["steps"] for g in games.values()),
          "by30", sum(r<=30 for r in rounds), "seat2", sum(k[1]==2 for k in games))
    for key in ("units","hp"):
        gaps = [x[key][0]-x[key][1] for x in p]
        print(key, "ahead", sum(v>0 for v in gaps), "median", median(gaps))


if __name__ == "__main__":
    for name in ("B","K"):
        a,b = [losses(106501,i,name) | losses(106801,i,name) for i in (0,100)]
        print(name, "common", sorted(a.keys() & b.keys()))
        describe("control",a)
        describe("candidate",b)
        describe("new",{k:b[k] for k in b.keys()-a.keys()})
