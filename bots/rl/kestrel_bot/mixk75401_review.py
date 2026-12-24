"""D222 landmark analysis. Never classify on switches after the landmark."""
from pathlib import Path
from collections import Counter
from itertools import product
import json

root = Path("outputs/kestrel/ccnu/test75401")
log = root.with_suffix(".log").read_text()
assert "TEST_COMPLETE" in log and len(list(root.glob("*.json"))) == 96
groups, outcomes, totals = Counter(), Counter(), Counter()
for seed,seat in product(range(75401,75449),(1,2)):
    g = json.loads((root/f"{seed}-{seat}.json").read_text())
    assert (g["seed"],g["seat"],g["opponent"])==(seed,seat,"K")
    h = g["history"]
    assert all(b["rounds"]==a["rounds"]+1 and b["step"]>a["step"] for a,b in zip(h,h[1:]))
    snap = g["snapshot"]
    assert (snap is not None)==(g["decisions"]>1024)
    assert g["active"]==(snap is not None and snap["units"][0]>=2*max(1,snap["units"][1]))
    totals[g["active"],g["result"],g["reason"]] += 1
    distances = [r["enemy"] for r in h]
    i = next((j for j,d in enumerate(distances) if d<=1),None)
    if i is None:
        groups["never"] += 1
    elif distances[i]==0:
        groups["direct"] += 1
    elif 0 in distances[i:i+3]:
        groups["early invasion"] += 1
    elif i+2>=len(h):
        groups["early stop"] += 1
    else:
        label = "persistent" if distances[i:i+3]==[1]*3 else "other"
        active = h[i+2]["step"]>1024 and g["active"]
        groups[label,active] += 1
        outcomes[label,active,0 in distances[i+3:],g["result"]] += 1
print(groups,outcomes,totals,sep="\n")
