from control80701_review import ROOT,json
from collections import Counter
from statistics import median
import sys


def review(first):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    games = []
    for j in range(32):
        for i in range(4):
            pair = json.loads((root/f"{first+100*j}-{i}.json").read_text())
            assert len(pair)==2
            for r in pair:
                assert 0<r["n"]<=1024
                assert set(r["selected"])<=set(r["eligible"])<=set(r["occupied"])<=set(range(r["n"]))
                if r["end"]:
                    assert r["end"]["seat"]==1+i%2 and r["end"]["opponent"]=="K"
                else:
                    assert r["n"]==1024
            games.append(pair)
    for label, pairs in (("all",games),("first",games[::2]),("second",games[1::2])):
        print(label)
        for k in range(2):
            print(Counter((p[k]["end"] or {}).get("result","open") for p in pairs))
        for event in ("occupied","eligible","selected"):
            times = [[r[event][0]+1 if r[event] and r[event][0]<min(x["n"] for x in p)
                      else None for r in p] for p in pairs]
            print(event,Counter(tuple(map(bool,t)) for t in times),
                  [median([v for v in col if v] or [None]) for col in zip(*times)])


if __name__=="__main__":
    review(int(sys.argv[1]) if len(sys.argv)>1 else 94601)
