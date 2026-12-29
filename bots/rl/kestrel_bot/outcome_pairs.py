"""Round-ten differences and outcomes, retaining both games per seed."""
from pathlib import Path
from collections import Counter
from statistics import mean
from random import Random
import sys
from early_summary import read


def report(root):
    rows = read(root/"exchange115301.log")
    games = {}
    for stem in ("lead114301","lead114401","cross115001"):
        batch = read(root/(stem+".log"))
        assert len(batch) == 64 and not games.keys() & batch.keys()
        games.update(batch)
    assert rows.keys() == games.keys()
    stats = {}
    for key,row in rows.items():
        s,p = key
        assert row["trace"][-1][:2] == [10,2]
        b,d,h = [v[p-1]-v[2-p] for v in row["trace"][-1][2:5]]
        stats[key] = (b-d,b,-d,h)
    seeds = sorted(s for s,p in games if p == 1)
    assert list(map(sum,zip(*stats.values())))[:3] == [-85,-34,-51]
    pairs = {s:tuple(games[s,p]["result"] for p in (1,2)) for s in seeds}
    print(Counter(pairs.values()))
    for j,name in enumerate(("units","buys","survival","hp")):
        print(name)
        for p in (1,2):
            print(p,Counter(((x[j]>0)-(x[j]<0),games[s,k]["result"])
                            for (s,k),x in stats.items() if p==k))
        groups = []
        for label in ("both win","both loss","split","open"):
            vals = [stats[s,1][j]+stats[s,2][j] for s,r in pairs.items()
                    if label == ("open" if "open" in r else "split" if r[0]!=r[1] else "both "+r[0])]
            groups.append(vals)
            print(label,len(vals),sum(vals),round(mean(vals)/2,3) if vals else None)
        rng = Random(459)
        a,b = groups[:2]
        boot = sorted((mean(rng.choices(a,k=len(a)))-mean(rng.choices(b,k=len(b))))/2
                      for _ in range(5000))
        print("CI",boot[125],boot[4874])
        for start in (114301,114401,115001):
            print(start,[sum(stats[s,1][j]+stats[s,2][j] for s in range(start,start+32)
                             if pairs[s]==(r,r)) for r in ("win","loss")])


if __name__ == "__main__":
    report(Path(sys.argv[1]))
