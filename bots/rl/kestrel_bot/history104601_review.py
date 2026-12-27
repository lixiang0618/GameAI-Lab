from control80701_review import ROOT,json
from collections import Counter
from statistics import median
import sys


def review(first):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    for tag in (("old",) if first==104701 else ("champion","old")):
        rows = []
        for seed in range(first,first+64):
            for seat in (1,2):
                row = json.loads((root/f"{seed}-{seat}.json").read_text())[tag]
                assert (row["seed"],row["seat"])==(seed,seat)
                limit = max(row["moves"])
                assert limit<=8192 and (row["result"]!="open" or limit==8192)
                assert ("4096" in row["marks"])==(limit>4096)
                rows.append(row)
        print(tag,Counter((r["result"],r["reason"]) for r in rows),median(r["position"]["rounds"] for r in rows))
        print(Counter((a["result"],b["result"]) for a,b in zip(rows[::2],rows[1::2])))
        for sub in (rows[::2],rows[1::2]):
            print(Counter(r["result"] for r in sub),Counter("open" if "4096" in r["marks"] else r["result"] for r in sub))
        for key in ("256","512","1024","2048","4096","round200"):
            print(key,Counter((r["result"],all(m[t][0]>m[t][1] for t in ("hp","units")))
                              for r in rows if (m:=r["marks"].get(key))))


if __name__=="__main__":
    review(int(sys.argv[1]) if len(sys.argv)>1 else 104601)
