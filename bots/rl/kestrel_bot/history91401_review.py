"""Compare matched decisions, with blocks as the unit of sensitivity."""
from control80701_review import ROOT, json
from collections import defaultdict
from statistics import mean
import sys


def review(first):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    blocks = defaultdict(list)
    for j in range(32):
        for i in range(4):
            name = f"{88201+100*j}-{i}.json"
            rows = json.loads((root/name).read_text())
            if first==91401:
                source = ROOT/f"test{88201+1600*(j//16)}"/name
                c = json.loads(source.read_text())["valley"]["groups"].get("guard",{})
                assert len(rows)==c.get("n",0)
                assert sum(r["selected"] for r in rows)==c.get("selected",0)
                assert abs(sum(r["current"][0] for r in rows)-c.get("mass",0))<1e-5
            if rows:
                for tag in ("all",f"seat{1+i%2}",f"batch{j//16}"):
                    blocks[tag].append(rows)
    for tag, group in blocks.items():
        rows = sum(group,[])
        print(tag,len(group),len(rows))
        for k in range(3):
            delta = [mean(r["current"][k]-r["old"][k] for r in b) for b in group]
            print(k,*[round(sum(r[t][k] for r in rows),4) for t in ("old","current")],
                  "block change",round(mean(delta),5),sum(x>0 for x in delta),sum(x<0 for x in delta))


if __name__=="__main__":
    review(int(sys.argv[1]) if len(sys.argv)>1 else 91401)
