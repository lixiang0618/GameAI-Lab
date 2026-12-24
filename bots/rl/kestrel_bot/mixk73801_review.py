"""Development-only follow-up of delayed finishes, without recoding gate outcomes."""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
import json

root = Path("outputs/kestrel/ccnu/test73801")
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
assert len(list(root.glob("*.json"))) == 128
games = []
for seed, name, seat in product(range(73801,73817), ("AdvancedBot","MasterBot","K","B"), (1,2)):
    g = json.loads((root/f"{seed}-{name}-{seat}.json").read_text())
    assert (g["seed"],g["opponent"],g["seat"]) == (seed,name,seat)
    assert 0 < g["decisions"] <= 16384 and g["result"] in ("win","loss","open","draw")
    assert g["result"] != "open" or g["decisions"] == 16384
    games.append(g)
for limit in (4096,8192,16384):
    print(limit,Counter(g["result"] if g["decisions"]<=limit else "open" for g in games))
    counts, steps, rounds = Counter(), [], []
    for g in games:
        if g["decisions"] <= limit:
            continue
        p = g["potential_samples"][limit//128]
        assert p["step"] == limit
        ahead = all(p[k][0] > p[k][1] for k in ("units","hp"))
        counts[g["opponent"],ahead,g["result"]] += 1
        if ahead and g["result"] != "open":
            steps.append(g["decisions"]-limit)
            rounds.append(g["completed_rounds"]-p["rounds"])
    print(counts)
    for values in (steps,rounds):
        if values:
            print(min(values),median(values),max(values))
print(Counter((g["opponent"],g["result"]) for g in games))
