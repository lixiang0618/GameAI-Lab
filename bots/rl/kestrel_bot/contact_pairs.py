"""Compare full rounds before either seat swap has seen an attack."""
from collections import Counter
from pathlib import Path
from random import Random
import sys
from early_summary import read


def report(root):
    rows = read(root/"exchange115301.log")
    seeds = [s for a in (114301,114401,115001) for s in range(a,a+32)]
    assert set(rows) == {(s,p) for s in seeds for p in (1,2)}
    pre = {}
    for key, row in rows.items():
        assert [x[:2] for x in row["trace"]] == [[t,p] for t in range(1,11) for p in (1,2)]
        pre[key] = min((e[1] for e in row["events"]), default=10)
        assert not any(sum(x[3]) for x in row["trace"][:2*pre[key]])
    print("complete rounds before attack",Counter(pre.values()))
    for t in [*range(1,11),"common","own"]:
        buys, deaths = [], []
        for s in seeds:
            pair = [0,0]
            common = min(pre[s,1],pre[s,2])
            for p in (1,2):
                n = common if t == "common" else pre[s,p] if t == "own" else t
                if n:
                    for j,col in enumerate(rows[s,p]["trace"][2*n-1][2:4]):
                        pair[j] += col[p-1]-col[2-p]
            buys.append(pair[0])
            deaths.append(pair[1])
        batches = [buys[i:i+32] for i in (0,32,64)]
        rng = Random(457)
        boot = sorted(sum(sum(rng.choices(b,k=32)) for b in batches)/192 for _ in range(5000))
        print(t,sum(buys),list(map(sum,batches)),sum(deaths),sum(buys)-sum(deaths),
              sum(x<0 for x in buys),sum(x>0 for x in buys),round(boot[125],3),round(boot[4874],3))
        if t == 10:
            assert (sum(buys),sum(deaths)) == (-34,51)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
