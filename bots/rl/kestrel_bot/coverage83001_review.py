from collections import Counter, defaultdict
from control80701_review import ROOT, json, product

root = ROOT/"test83001"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
assert len(list(root.glob("*.json"))) == 32
for mode in ("False","pair"):
    total = Counter()
    layouts = defaultdict(Counter)
    for i,j in product(range(4),repeat=2):
        rows = json.loads((root/f"{i}-{83001+100*j}-{mode}.json").read_text())
        assert len(rows)==2 and not rows[0]["continued"]
        start = Counter()
        for row in rows:
            assert all(len(row[k])==64 for k in ("batch","rng","actions"))
            assert sum(c["steps"] for c in row["groups"].values())==1024
            for key,c in row["groups"].items():
                start.update(c)
                layouts[key.split("|")[0].split("_")[0]].update(c)
        total.update(start)
        total["continued"] += rows[1]["continued"]
        total["exposed"] += start["eligible"]>0
        total["used"] += start["selected"]>0
    print(mode,total,dict(layouts))
