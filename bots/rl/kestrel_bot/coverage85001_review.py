from collections import Counter, defaultdict
from control80701_review import ROOT,json,product
import sys

first = int(sys.argv[1]) if len(sys.argv)>1 else 85001
root = ROOT/f"test{first}"
assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
assert len(list(root.glob("*.json")))==64
groups = defaultdict(Counter)
for i,j in product(range(4),range(16)):
    data = json.loads((root/f"{first+100*j}-{i}.json").read_text())
    a,b = data["valley"],data["pair"]
    assert a["starts"][0][:2]==b["starts"][0][:2]
    layouts = {r[2] for r in b["starts"]}
    tag = "mixed" if len(layouts)>1 else "same" if layouts=={"valley"} else "variant"
    if tag=="same":
        assert a==b
    for mode,row in data.items():
        assert all(s[1]==1+i%2 for s in row["starts"])
        c = Counter(row["counts"])
        assert c["steps"]==1024
        c.update(blocks=1,exposed=int(c["eligible"]>0),used=int(c["selected"]>0))
        for label in (tag,1+i%2):
            groups[label,mode].update(c)
for k,v in groups.items():
    print(k,dict(v))
