from control80701_review import ROOT,json
import numpy as np


def review():
    root = ROOT/"test105201"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    labels = ("hurt","attack","dead_no_attack","dead_attacked","dead")
    counts = np.zeros((64,2,70,2,len(labels)+1))
    for j in range(64):
        for seat in (1,2):
            name = f"{104701+j}-{seat}.json"
            rows = json.loads((root/name).read_text())
            assert [r[:3] for r in rows]==json.loads((ROOT/"test105001"/name).read_text())
            for i,b,d,h,a in rows:
                if b>70:
                    continue
                assert all(x is None or b<=x<=(d or 80) for x in (h,a))
                dead = d is not None and d<=b+10
                hurt = h is not None and h<=b+10
                attack = a is not None and a<=b+10
                assert not dead or hurt
                counts[j,(seat-1)^i,b-1,i] += [1,hurt,attack,dead and not attack,dead and attack,dead]
    draws = np.random.default_rng(335).multinomial(64,[1/64]*64,size=2000)
    for k,label in enumerate(labels,1):
        c = counts[..., [0,k]]
        def rates(z):
            n = z[...,0]
            w = n.min(axis=-1)
            return ((z[...,1]/np.maximum(n,1))*w[...,None]).sum(axis=(-3,-2))/w.sum(axis=(-2,-1))[...,None]
        z = c.sum(axis=0)
        boot = rates((draws@c.reshape(64,-1)).reshape(-1,*z.shape))
        print(label,rates(z),np.quantile(boot[:,0]-boot[:,1],[.025,.975]),rates(z[:1]),rates(z[1:]))


if __name__=="__main__":
    review()
