"""Compare generic and factory-specific attacks on matched openings."""
from collections import Counter
from random import Random
from control80701_review import ROOT, json, product

root = ROOT/"test82601"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
assert len(list(root.glob("*.json")))==128
rng = Random(82601)
boot = [0]*10000
for first in (82301,82401):
    totals,changes,delta = Counter(),Counter(),Counter()
    for seed,seat in product(range(first,first+32),(1,2)):
        name = f"{seed}-{seat}.json"
        pairs = json.loads((ROOT/f"test{first}"/name).read_text())
        controls = json.loads((root/name).read_text())
        assert set(controls)=={k for k,p in pairs.items() if p["event"] and p["event"]["changed"]}
        for key,p in pairs.items():
            a,b = p["runs"]
            c = a
            if key in controls:
                rec = controls[key]
                c = rec["game"]
                assert (c["seed"],c["seat"],c["opponent"])==(seed,seat,"K")
                assert rec["event"]["turn"]==p["event"]["turn"]
                if rec["same"]:
                    assert all(v==b[k] for k,v in c.items() if k!="seconds")
                    totals["same"] += 1
                else:
                    changes[seat,c["result"],b["result"]] += 1
            for label,g in zip(("base","factory","generic"),(a,b,c)):
                totals[label] += g["result"]=="win"
            delta[seed] += (b["result"]=="win")-(c["result"]=="win")
    print(first,totals,changes)
    for i in range(len(boot)):
        boot[i]+=sum(rng.choices(list(delta.values()),k=32))
boot.sort()
print(boot[250],boot[9749])
