from collections import Counter, defaultdict
from control80701_review import ROOT, json

root = ROOT/"test81301"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
expected = {(p.name,k) for p in ROOT.glob("test81[012]01/*.json")
            for k,g in json.loads(p.read_text())["games"].items() if g["hq"]}
groups = defaultdict(Counter)
for file in root.glob("*.json"):
    row = json.loads(file.read_text())
    expected.remove((row["source"],row["path"]))
    assert 0 <= row["possible"] <= row["moves"]
    c = groups[row["reason"] if row["result"]=="loss" else row["result"]]
    c.update(n=1,direct=int(row["direct"]),reachable=int(row["possible"]>0),
             moves=row["moves"],possible=row["possible"])
assert not expected
print(dict(groups))
