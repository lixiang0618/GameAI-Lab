"""Paired, batch-normalized actor derivatives. No model or optimizer updates."""
from credit83401_review import ROOT, Counter, sqrt, isfinite, json
import sys


def report(label, values):
    total = sum(values)
    loo = [(total-x)/15 for x in values]
    mass = sum(map(abs, values))
    assert len(values)==16 and all(map(isfinite, values))
    print(label, "pos/neg", sum(x>0 for x in values), sum(x<0 for x in values),
          "mean", total/16, "peak", max(map(abs, values))/mass if mass else None,
          "leave-one-out", min(loo), max(loo))


def review(first):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==64
    for key in ("guard", "other"):
        diff = [0.0]*16
        for mode, sign in (("valley",-1), ("pair",1)):
            totals = Counter()
            values = []
            for j in range(16):
                rows = []
                for i in range(4):
                    data = json.loads((root/f"{first+j*100}-{i}.json").read_text())
                    assert data["pair"]["starts"][0][:2]==data["valley"]["starts"][0][:2]
                    r = data[mode]
                    assert sum(r["maps"].values())==1024
                    assert len({s[2] for s in r["starts"]})==1
                    assert all(s[1]==1+i%2 and (s[2]=="valley")==(mode=="valley")
                               for s in r["starts"])
                    rows.append(r)
                mu = sum(r["adv"] for r in rows)/4096
                sd = sqrt(sum(r["square"] for r in rows)/4096-mu**2)
                c = Counter()
                for r in rows:
                    c.update(r["groups"].get(key,{}))
                totals.update(c)
                values.append((c["weighted"]-mu*c["score"])/(sd+1e-8)/4096)
                diff[j] += sign*values[-1]
            print(key, mode, totals["n"], totals["selected"], totals["mass"])
            report(mode, values)
        report("pair-valley", diff)


if __name__=="__main__":
    review(int(sys.argv[1]) if len(sys.argv)>1 else 88201)
