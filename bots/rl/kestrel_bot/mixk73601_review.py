from collections import Counter
from itertools import product
import json
from pathlib import Path

root = Path("outputs/kestrel/ccnu/test73601")
log = root.with_suffix(".log").read_text()
assert "TEST_COMPLETE" in log and len(list(root.glob("*.json"))) == 160
for first in (73601,73701):
    totals = Counter()
    minimum = 20
    for name in ("AdvancedBot","MasterBot","K","B"):
        counts = Counter()
        for seed,seat in product(range(first,first+10),(1,2)):
            g = json.loads((root/f"{seed}-{name}-{seat}.json").read_text())
            assert (g["seed"],g["opponent"],g["seat"]) == (seed,name,seat)
            assert 0 < g["decisions"] <= 4096 and g["result"] in ("win","loss","open","draw")
            if g["result"] == "open":
                assert g["decisions"] == 4096
            counts[g["result"]] += 1
        minimum = min(minimum,counts["win"])
        totals.update(counts)
        print(name,counts)
    passed = totals["win"]>=56 and totals["open"]<=4 and minimum>=12
    assert f"GATE {first} {passed}" in log
    print(first,totals,passed)
