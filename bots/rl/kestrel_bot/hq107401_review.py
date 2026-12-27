"""Conditional probability of keeping an attack, given a move by the same unit."""
from collections import defaultdict
from statistics import median
from hq107001_review import root, json

folder = root.parent/"test107401"
assert len(list(folder.glob("*.json"))) == 256
groups = defaultdict(list)
for path in root.glob("*.json"):
    before = json.loads(path.read_text())
    for tag,row in json.loads((folder/path.name).read_text()).items():
        assert 0 <= row["keep"] < row["n"]
        assert 0 <= row["mass"] <= row["move"] + 1e-6 and row["move"] > 0
        groups[path.stem[-1],before[tag]["reason"]].append(row)
assert sum(map(len, groups.values()))==71
for key, rows in sorted(groups.items()):
    options = [r for r in rows if r["keep"]]
    print(key,len(rows),len(options), "medians among feasible")
    if options:
        print("absolute",median(r["mass"] for r in options),
              "conditional",median(r["mass"]/r["move"] for r in options),
              "share",median(r["keep"]/r["n"] for r in options))
