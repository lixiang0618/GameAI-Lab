"""Pool only unmodified head-to-head arms, resampling seat pairs within batch."""
from control80701_review import ROOT,json
from collections import Counter
import numpy as np


def review():
    rng = np.random.default_rng(342)
    delta = np.zeros(10000)
    all_rows = []
    for first,tag in ((104601,"old"),(104701,"old"),(105801,"base")):
        root = ROOT/f"test{first}"
        assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
        assert len(list(root.glob("*.json")))==128
        rows = []
        for seed in range(first,first+64):
            for seat in (1,2):
                r = json.loads((root/f"{seed}-{seat}.json").read_text())[tag]
                assert (r["seed"],r["seat"])==(seed,seat)
                assert (max(r["moves"])>4096)==("4096" in r["marks"])
                rows.append(r)
        all_rows.extend(rows)
        scores = np.array([{"win":1,"loss":-1,"open":0,"draw":0}[r["result"]] for r in rows])
        delta += rng.multinomial(64,[1/64]*64,size=len(delta))@scores.reshape(64,2).sum(1)
        print(first,Counter(r["result"] for r in rows))
    for rows in (all_rows,all_rows[::2],all_rows[1::2]):
        print(Counter(r["result"] for r in rows))
    for key in ("4096","round200"):
        def lead(m):
            a,b = (m[t][0]-m[t][1] for t in ("units","hp"))
            return "ahead" if min(a,b)>0 else "behind" if max(a,b)<0 else "mixed"
        print(key,Counter((lead(m),r["result"]) for r in all_rows if (m:=r["marks"].get(key))))
    print("win minus loss pp",np.quantile(delta/len(all_rows)*100,[.025,.975]))


if __name__=="__main__":
    review()
