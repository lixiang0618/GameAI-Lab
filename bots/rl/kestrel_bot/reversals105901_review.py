"""Check whether early dual leads reverse. Keep censored games separate."""
from control80701_review import ROOT,json
from collections import Counter


def review():
    for first,tag in ((104701,"old"),(105801,"base"),(105901,"base")):
        root = ROOT/f"test{first}"
        assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
        assert len(list(root.glob("*.json")))==128
        rows = []
        for seed in range(first,first+64):
            for seat in (1,2):
                row = json.loads((root/f"{seed}-{seat}.json").read_text())[tag]
                assert (row["seed"],row["seat"])==(seed,seat)
                rows.append(row)
        for limit in (256,512,1024,2048,4096):
            c = Counter()
            for r in rows:
                m = r["marks"].get(str(limit))
                assert (m is not None)==(max(r["moves"])>limit)
                if m is None:
                    c["ended"] += 1
                    continue
                assert max(m["moves"])==limit
                a,b = (m[t][0]-m[t][1] for t in ("units","hp"))
                if a*b<=0:
                    c["mixed"] += 1
                elif r["result"] in ("open","draw"):
                    c[r["result"]] += 1
                elif (a>0)==(r["result"]=="win"):
                    c["held"] += 1
                else:
                    c["reversed"] += 1
            print(first,limit,dict(c))


if __name__=="__main__":
    review()
