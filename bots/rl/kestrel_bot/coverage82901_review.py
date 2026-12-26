from control80701_review import ROOT, json
from collections import Counter, defaultdict

root = ROOT/"test82901"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
assert len(list(root.glob("*.json")))==40
for mode in ("False","pair"):
    groups = defaultdict(Counter)
    total = Counter()
    for block in range(80,100):
        data = json.loads((root/f"{mode}-{block}.json").read_text())
        assert sum(v["steps"] for v in data.values())==1024
        for key,v in data.items():
            groups[key].update(v)
            total.update(v)
    print(mode,total)
    for k,v in groups.items():
        print(k,v)
