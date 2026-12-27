from control80701_review import ROOT,json
import numpy as np


def review():
    root = ROOT/"test105301"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    c = np.zeros((64,2,11,8,2,8))
    for j in range(64):
        for seat in (1,2):
            name = f"{104701+j}-{seat}.json"
            rows = json.loads((root/name).read_text())
            saved = json.loads((ROOT/"test105201"/name).read_text())
            for hit,(i,b,d,h,a) in zip(rows,saved,strict=True):
                assert (hit and hit[0])==a
                if b>70 or not hit or a>b+10:
                    continue
                n,hp,t,target,dealt,taken = hit
                assert 0<=dealt<=target and 0<=taken<=hp and n>=b
                c[j,(seat-1)^i,n-b,"WMCAKRSB".index(t),i] += [
                    1,dealt-taken,dealt==target,hp,target,taken==hp,d is not None and d<=b+10,n-b]
    def rates(z):
        n = z[...,0]
        w = n.min(axis=-1)
        return (z[...,1:]/np.maximum(1,n[...,None])*w[...,None,None]).sum(axis=(0,1,2))/w.sum()
    z = c.sum(axis=0)
    raw = z.sum(axis=(0,1,2))
    print("n net kill hp target immediateDeath dead10 age",raw[:,0],raw[:,1:]/raw[:,:1])
    print("matched",rates(z))
    rng = np.random.default_rng(336)
    samples = []
    for draw in rng.integers(64,size=(1000,64)):
        x,y = rates(c[draw].sum(axis=0))
        samples.append(x-y)
    print("CI",np.quantile(samples,[.025,.975],axis=0))


if __name__=="__main__":
    review()
