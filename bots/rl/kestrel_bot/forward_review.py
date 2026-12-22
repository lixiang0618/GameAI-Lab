"""Compare matched forward games at fixed combined action counts."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

first = int(sys.argv[1])
assert first in (70601, 70701)
root = Path("outputs/kestrel/ccnu") / f"test{first}"
groups = defaultdict(list)
for seed in range(first, first + (20 if first == 70601 else 40)):
    for seat in (1, 2):
        pair = []
        for model in ("control", "mixk"):
            g = json.loads((root / f"forward-{seed}-old-{seat}-{model}.json").read_text())
            assert (g["seed"], g["seat"], g["model"], g["opponent"], g["board"], g["base"]) == (seed, seat, model, "old", "forward", seed*100+10)
            pair.append(g)
        groups[tuple(g["result"] for g in pair)].append(pair)
for key, pairs in groups.items():
    print(key, len(pairs), "seat1", sum(a["seat"] == 1 for a,b in pairs))
    for t in (512, 1024):
        deltas = []
        for pair in pairs:
            snaps = [v for g in pair for v in g["trace"] if sum(v["moves"]) == t]
            if len(snaps) == 2:
                a,b = snaps
                deltas.append([b[k][0]-b[k][1]-a[k][0]+a[k][1] for k in ("units","hp")])
        print(t, len(deltas), [median(x) for x in zip(*deltas)], "hp negative", sum(h < 0 for u,h in deltas))
