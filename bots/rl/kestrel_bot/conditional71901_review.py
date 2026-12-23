from collections import Counter
from itertools import product
from pathlib import Path
import json

root = Path("outputs/kestrel/ccnu/test71901")
assert len(list(root.glob("*.json"))) == 256
pairs = []
bots = ("B","K","MasterBot","AdvancedBot")
for seed,seat,bot in product(range(71901,71917),(1,2),bots):
    pair = []
    for arm in ("base","conditional"):
        g = json.loads((root/f"{seed}-{seat}-{bot}-{arm}.json").read_text())
        assert (g["seed"],g["seat"],g["opponent"],g["arm"],g["board"]) == (seed,seat,bot,arm,"valley")
        assert g["path"] == "mixk70001/batch2048/step3569664.pt"
        assert (g["snapshot"] is not None) == (g["decisions"]>2048)
        pair.append(g)
    a,b = pair
    s = a["snapshot"]
    assert s == b["snapshot"]
    active = s is not None and s["units"][0]>=2*max(1,s["units"][1])
    assert a["temperature"]==1 and b["temperature"]==(.85 if active else 1)
    if not active:
        assert all(a[k]==b[k] for k in ("digest","decisions","round","result","reason"))
    pairs.append(pair)
print("active",sum(b["temperature"]<1 for a,b in pairs))
for bot,seat in [(None,None),*product(bots,(1,2))]:
    rows = [r for r in pairs if not bot or (r[0]["opponent"],r[0]["seat"])==(bot,seat)]
    for games in zip(*rows):
        stats=[]
        for t in (4096,8192,200,None):
            c=Counter("open" if t and (g["round"] if t==200 else g["decisions"])>t else g["result"] for g in games)
            stats.append(tuple(c[k] for k in ("win","loss","open")))
        print(bot,seat,games[0]["arm"],stats)
        if bot=="B":
            print([(g["reason"],g["decisions"],g["round"]) for g in games if g["result"]=="loss"])
print(Counter((a["decisions"]>4096,b["decisions"]>4096) for a,b in pairs))
