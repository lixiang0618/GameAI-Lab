"""Compare matched forward games at fixed combined action counts."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

first = int(sys.argv[1])
assert first in (70601, 70701)
root = Path("outputs/kestrel/ccnu") / f"test{first}"
groups = defaultdict(list)
wins = Counter()
net = Counter()
if first == 70701:
    assert len(list(root.glob("*.json"))) == 160
for seed in range(first, first + (20 if first == 70601 else 40)):
    for seat in (1, 2):
        pair = []
        for model in ("control", "mixk"):
            g = json.loads((root / f"forward-{seed}-old-{seat}-{model}.json").read_text())
            assert (g["seed"], g["seat"], g["model"], g["opponent"], g["board"], g["base"]) == (seed, seat, model, "old", "forward", seed*100+10)
            for name, path in dict(control="long65401/batch2048/step3569664.pt",
                                   mixk="mixk70001/batch2048/step3569664.pt",
                                   old="control_v1/step3241984.pt").items():
                assert g["paths"][name] == path
            wins[model, seat, g["result"]] += 1
            net[seed] += (1 if model == "mixk" else -1) * (g["result"] == "win")
            pair.append(g)
        groups[tuple(g["result"] for g in pair)].append(pair)
print(wins, "seed differences", Counter(net.values()), "net", sum(net.values()))
# Swap both seats together within a seed under the exchangeability null.
counts = Counter({0: 1})
for delta in net.values():
    next_counts = Counter()
    for total, count in counts.items():
        next_counts[total + delta] += count
        next_counts[total - delta] += count
    counts = next_counts
assert sum(counts.values()) == 2 ** len(net)
tail = sum(n for total, n in counts.items() if abs(total) >= abs(sum(net.values())))
print("two-sided seed sign flip", tail / sum(counts.values()))
groups["all"] = [pair for pairs in groups.values() for pair in pairs]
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

# Equal action counts need not represent equal game rounds.
for t in (512, 1024):
    offsets = []
    for pair in groups["all"]:
        rounds = [v["rounds"] for g in pair for v in g["trace"] if sum(v["moves"]) == t]
        if len(rounds) == 2:
            offsets.append(rounds[1] - rounds[0])
    if offsets:
        print(t, "round offsets", len(offsets), "equal", offsets.count(0),
              "median absolute", median(map(abs, offsets)), "range", min(offsets), max(offsets))
