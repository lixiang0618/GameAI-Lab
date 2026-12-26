from collections import Counter
from math import sqrt, isfinite
from control80701_review import ROOT,json
import sys


def review(first):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==64
    for key in ("guard","other"):
        values = []
        totals = Counter()
        for j in range(16):
            rows = [json.loads((root/f"{first+100*j}-{i}.json").read_text()) for i in range(4)]
            assert all(sum(r["maps"].values())==1024 for r in rows)
            mu = sum(r["adv"] for r in rows)/4096
            sd = sqrt(sum(r["square"] for r in rows)/4096-mu**2)
            c = Counter()
            for r in rows:
                c.update(r["groups"].get(key,{}))
            totals.update(c)
            values.append((c["weighted"]-mu*c["score"])/(sd+1e-8)/4096)
        assert all(map(isfinite,values))
        peak = max(values,key=abs)
        print(key,totals,"positive/negative",sum(x>0 for x in values),sum(x<0 for x in values),
              "mean",sum(values)/16,"peak share",abs(peak)/sum(map(abs,values)),
              "without peak",(sum(values)-peak)/15)


if __name__=="__main__":
    review(int(sys.argv[1]) if len(sys.argv)>1 else 83401)
