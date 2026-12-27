"""Match actual player seat and purchase round, resampling whole seed pairs."""
from control80701_review import ROOT,json
import numpy as np


def review():
    root = ROOT/"test105001"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    counts = np.zeros((64,2,80,2,4))
    for j in range(64):
        for seat in (1,2):
            name = f"{104701+j}-{seat}.json"
            rows = json.loads((root/name).read_text())
            saved = json.loads((ROOT/"test104901"/name).read_text())["80"]
            for i,r in enumerate(saved):
                assert sum(x==i for x,_,_ in rows)==r["buy"].get("W",0)
                assert sum(x==i and d is not None for x,_,d in rows)==r["dead"].get("W",0)
            for i,b,d in rows:
                assert 1<=b<=80 and (d is None or b<=d<=80)
                counts[j,(seat-1)^i,b-1,i] += [1]+[int(d is not None and d<=b+h) for h in (5,10,20)]
    rng = np.random.default_rng(334)
    draws = rng.multinomial(64,[1/64]*64,size=2000)
    for k,h in enumerate((5,10,20),1):
        c = counts[:,:,:80-h,:][:,:,:,:,[0,k]]
        def rates(a):
            n = a[...,0]
            w = n.min(axis=-1)
            return ((a[...,1]/np.maximum(n,1))*w[...,None]).sum(axis=(-3,-2))/w.sum(axis=(-2,-1))[...,None]
        z = c.sum(axis=0)
        boot = rates((draws@c.reshape(64,-1)).reshape(-1,*z.shape))
        print(h,z[...,0].sum(axis=(0,1)),rates(z),np.quantile(boot[:,0]-boot[:,1],[.025,.975]),
              "seats",rates(z[:1]),rates(z[1:]))
        print("cohorts", [rates(z[:,i:i+20]).round(4).tolist() for i in range(0,80-h,20)])


if __name__=="__main__":
    review()
