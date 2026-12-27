from control80701_review import ROOT,json
from collections import Counter
from statistics import median
import sys


def review(first, opponent):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    pairs = []
    for seed in range(first,first+64):
        for seat in (1,2):
            pair = json.loads((root/f"{seed}-{seat}.json").read_text())
            assert len(pair)==2
            for r in pair:
                assert (r["seed"],r["seat"],r["opponent"])==(seed,seat,opponent)
                assert r["age"]<=8192 and (r["result"]!="open" or r["age"]==8192)
                assert ("4096" in r["marks"])==(r["age"]>4096)
            pairs.append(pair)
    print(Counter(tuple(r["result"] for r in p) for p in pairs))
    print("seed win delta",Counter(sum((b["result"]=="win")-(a["result"]=="win")
          for a,b in pairs[i:i+2]) for i in range(0,128,2)))
    for rows in zip(*pairs):
        print(Counter((r["result"],r["reason"]) for r in rows),median(r["position"]["rounds"] for r in rows))
        for sub in (rows[::2],rows[1::2]):
            print(Counter(r["result"] for r in sub),Counter(r["result"] if r["age"]<=4096 else "open" for r in sub))
        for mark in ("1024","4096","round200"):
            print(mark,Counter((r["result"],all(m[t][0]>m[t][1] for t in ("units","hp")))
                  for r in rows if (m:=r["marks"].get(mark))))


if __name__=="__main__":
    review(int(sys.argv[1]),sys.argv[2])
