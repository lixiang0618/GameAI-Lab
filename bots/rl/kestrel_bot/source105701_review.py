from control80701_review import ROOT,json
import numpy as np


def review(first=105701):
    root = ROOT/f"test{first}"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    games = []
    for seed in range(104701,104765):
        for seat in (1,2):
            x = np.array(json.loads((root/f"{seed}-{seat}.json").read_text()))
            assert x.shape==(4,2,2,2,6) and np.isfinite(x).all() and x.min()>=0
            assert np.allclose(x[...,0,0],x[...,1,0])
            assert (x[...,2:]<=x[...,:1]+1e-7).all()
            games.append(x)
    c = np.array(games).reshape(64,2,4,2,2,2,6).sum(1)
    def avg(x):
        return x[...,1:]/x[...,:1]
    def delta(x):
        r = avg(x)
        return r[...,0,:]-r[...,1,:]
    z = c.sum(0)
    print("overall",avg(z.sum((0,1))).round(5))
    print("actor",delta(z.sum(0)).round(5),"phase",delta(z.sum(1)).round(5))
    draws = np.random.default_rng(340).multinomial(64,[1/64]*64,size=2000)
    boot = (draws@c.sum((1,2)).reshape(64,-1)).reshape(-1,2,2,6)
    print("CI",np.quantile(delta(boot),[.025,.975],axis=0).round(5))


if __name__=="__main__":
    review()
