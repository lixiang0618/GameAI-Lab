import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
import sys

first = int(sys.argv[1])
root = Path(f"outputs/kestrel/ccnu/test{first}")
assert len(list(root.glob("*.json"))) == 128
pairs = []
early = 0
for seed, seat, bot in product(range(first, first+8), (1,2), ("AdvancedBot","MasterBot","K","B")):
    pair = []
    for t in (1., {70801:1.15,70901:0.85, 71001:0.85}[first]):
        g = json.loads((root / f"{seed}-{seat}-{bot}-{t}.json").read_text())
        assert (g["seed"],g["seat"],g["opponent"],g["temperature"],g["board"]) == (seed,seat,bot,t,"valley")
        assert g["path"] == "mixk70001/batch2048/step3569664.pt"
        pair.append(g)
    a,b = pair
    if min(a["decisions"],b["decisions"]) <= 2048:
        assert all(a[k]==b[k] for k in ("digest","result","reason","decisions"))
        early += 1
    pairs.append(pair)
print("early identical",early)
for group in zip(*pairs):
    for limit,key in [(4096,"decisions"),(8192,"decisions"),(200,"round"),(99999,"decisions")]:
        print(limit,Counter(g["result"] if g[key]<=limit else "open" for g in group))
    print(Counter((g["opponent"],g["result"],g["reason"]) for g in group if g["decisions"]>4096 or g["result"]!="win"))
print(Counter((a["decisions"]>4096,b["decisions"]>4096) for a,b in pairs))
diff=[b["decisions"]-a["decisions"] for a,b in pairs if a["result"]==b["result"]=="win" and a["decisions"]>2048]
print(len(diff),median(diff),sum(x<0 for x in diff))
