from control80701_review import ROOT,json
import numpy as np


def review():
    root = ROOT/"test105601"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    games = []
    for seed in range(104701,104765):
        for seat in (1,2):
            name = f"{seed}-{seat}.json"
            x = np.array(json.loads((root/name).read_text()))
            saved = json.loads((ROOT/"test105501"/name).read_text())
            move = np.array(saved["stats"])[:,:,saved["kinds"].index("move")]
            assert x.shape==(4,2,8,3) and np.isfinite(x).all() and x.min()>-1e-8
            assert np.allclose(x[...,0].sum(2),move[...,1],atol=1e-7,rtol=0)
            assert np.allclose(x[...,1:].sum((2,3)),move[...,4],atol=1e-7,rtol=0)
            games.append(x)
    total = np.sum(games,axis=0)
    for tag,z in zip(["all","new","old",20,40,60,80],
                     [total.sum((0,1)),*total.sum(0),*total.sum(1)]):
        m,s,d = z.T
        print(tag,"source/dest",np.round([s.sum(),d.sum()]/(s+d).sum(),4),
              "W share",round(m[0]/m.sum(),4),round((s+d)[0]/(s+d).sum(),4))
        if tag=="all":
            for t,(mass,src,dst) in zip("WMCAKRSB",z):
                print(t,round(mass,1),round(src/mass,4),round(dst/mass,4))


if __name__=="__main__":
    review()
