"""Prespecified supply landmarks for forward versus K."""
from collections import Counter, defaultdict
import sys
from control80701_review import ROOT, json, product


def review(first):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==64
    groups = defaultdict(Counter)
    for seed,seat in product(range(first,first+32),(1,2)):
        data = json.loads((root/f"{seed}-forward-{seat}.json").read_text())
        assert len(data["games"])==5 and data["board"]=="forward"
        for g in data["games"].values():
            assert (g["seed"],g["seat"],g["opponent"])==(seed,seat,"K")
            rows = g["supply"]
            c = groups[seat,g["result"]]
            c["total"] += 1
            if "13" not in rows:
                c["early"] += 1
                continue
            r = rows["13"]
            if r["hp"][0]<=r["hp"][1]:
                continue
            c["ahead"] += 1
            c["lost_factory"] += r["owned"]<2
            c["blocked"] += r["blocked"]>0
            if "18" not in rows:
                c["early_window"] += 1
                continue
            window = [rows[str(t)] for t in range(13,18)]
            n = sum(x["bought"] for x in window)
            c["full"] += 1
            c["both"] += n<=5 and any(x["owned"]<2 for x in window)
            c["offered_all"] += all(x["offered"] for x in window)
            c["bought"] += n
            c["low"] += n<=5
            c["lost_during"] += any(x["owned"]<2 for x in window)
    for k,c in sorted(groups.items()):
        print(k,dict(c),round(c["bought"]/c["full"],2) if c["full"] else None)


if __name__=="__main__":
    review(int(sys.argv[1]) if len(sys.argv)>1 else 81901)
