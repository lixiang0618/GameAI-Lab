from control80701_review import ROOT,json
import numpy as np


def review():
    root = ROOT/"test105401"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    c = np.zeros((64,2,2,7))
    for j in range(64):
        for seat in (1,2):
            name = f"{104701+j}-{seat}.json"
            rows = json.loads((root/name).read_text())
            saved = json.loads((ROOT/"test105201"/name).read_text())
            for probe,(i,b,d,h,a) in zip(rows,saved,strict=True):
                assert (probe is None)==(a is None)
                if not probe or b>70 or a>b+10:
                    continue
                n,lo,hi,(x,y) = probe
                assert n>=1 and all(lo-1e-4<=hp<=hi+1e-4 and 0<=p<=1.00001 for hp,p in (x,y))
                z = c[j,i,(seat-1)^i]
                z[0 if n==1 else 1 if lo==hi else 2] += 1
                if lo<hi:
                    z[3:] += x+y
    draws = np.random.default_rng(337).multinomial(64,[1/64]*64,size=2000)
    for s in (c.sum((1,2)),*c.sum(2).transpose(1,0,2),*c.sum(1).transpose(1,0,2)):
        z = s.sum(0)
        boot = draws@s
        print(z[:3],z[3:]/z[2],np.quantile((boot[:,3:5]-boot[:,5:])/boot[:,2:3],[.025,.975],axis=0))


if __name__=="__main__":
    review()
