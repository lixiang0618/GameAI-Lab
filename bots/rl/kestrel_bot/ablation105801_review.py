"""Compare frozen ablations, clustering both seats under each seed."""
from control80701_review import ROOT,json
from collections import Counter
import numpy as np
import sys


def summarize(pairs):
    assert len(pairs)==128
    for tag,rows in zip(("base","probe"),zip(*pairs)):
        for sub in (rows,rows[::2],rows[1::2]):
            print(tag,Counter(r["result"] for r in sub),
                  Counter("open" if "4096" in r["marks"] else r["result"] for r in sub))
        for key in ("1024","2048","4096","round200"):
            print(key,Counter((r["result"],all(m[t][0]>m[t][1] for t in ("hp","units")))
                              for r in rows if (m:=r["marks"].get(key))))
    print(Counter((a["result"],b["result"]) for a,b in pairs))
    draws = np.random.default_rng(341).multinomial(64,[1/64]*64,size=10000)
    for loss in (0,-1):
        score = dict(win=1,loss=loss,open=0,draw=0)
        d = np.array([score[b["result"]]-score[a["result"]] for a,b in pairs]).reshape(64,2)
        print("wins" if not loss else "wins-losses",d.sum(0),d.sum(),np.quantile(draws@d.sum(1),[.025,.975]))


def review(first,arm):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    pairs = []
    for seed in range(first,first+64):
        for seat in (1,2):
            row = json.loads((root/f"{seed}-{seat}.json").read_text())
            pair = row["base"],row[arm]
            for r in pair:
                assert (r["seed"],r["seat"])==(seed,seat)
                limit = max(r["moves"])
                assert limit<=8192 and (r["result"]!="open" or limit==8192)
                assert ("4096" in r["marks"])==(limit>4096)
            pairs.append(pair)
    summarize(pairs)


if __name__=="__main__":
    review(int(sys.argv[1]),sys.argv[2])
