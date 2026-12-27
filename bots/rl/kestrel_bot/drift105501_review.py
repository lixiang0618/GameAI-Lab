from control80701_review import ROOT,json
import numpy as np


def review():
    root = ROOT/"test105501"
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json")))==128
    games = []
    for seed in range(104701,104765):
        for seat in (1,2):
            name = f"{seed}-{seat}.json"
            row = json.loads((root/name).read_text())
            marks = json.loads((ROOT/"test104801"/name).read_text())["marks"]
            if not games:
                kinds = row["kinds"]
            assert kinds==row["kinds"]
            x = np.array(row["stats"])
            assert np.isfinite(x).all() and x.min()>-1e-8
            expected = [[[c.get(k,0) for k in kinds] for c in marks[n]["counts"]] for n in (19,39,59,79)]
            assert np.array_equal(x[...,0].cumsum(0),expected)
            assert np.allclose(x.sum(2)[...,1:3],np.ceil(x[...,0].sum(2)/8)[...,None],rtol=0,atol=1e-7)
            games.append(x)
    total = np.sum(games,axis=0)
    for label,z in zip(["all","new","old",20,40,60,80],
                       [total.sum((0,1)),*total.sum(0),*total.sum(1)]):
        kl = z[:,3:].sum()
        print(label,round(z[:,1].sum()),round(kl/z[:,1].sum(),5),round(z[:,3].sum()/kl,3),
              [(k,*(v[3:]/kl*100).round(2)) for k,v in zip(kinds,z) if v[3:].sum()>.02*kl])


if __name__=="__main__":
    review()
