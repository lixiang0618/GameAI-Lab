from early_summary import read
from pathlib import Path
from statistics import mean
import sys


def report(root):
    phase = read(root/"phase114601.log")
    early = read(root/"early114501.log")
    assert len(phase) == 128 and phase.keys() == early.keys()
    for key, row in phase.items():
        trace = row["trace"]
        assert [(x[0], x[1]) for x in trace] == [(i,p) for i in range(1,21) for p in (1,2)]
        assert [[t,b,d,h] for t,p,b,d,h,c in trace if p==2 and t in (5,10,20)] == early[key]["trace"][:3]
        assert all(0 <= c[j] <= d[j] for _,_,_,d,_,c in trace for j in (0,1))
    for start in (114301,114401,0):
        for i in (5,10,20):
            for seat in (1,2):
                values = []
                for (s,_), row in phase.items():
                    if start and not start <= s < start+32:
                        continue
                    _,_,b,d,h,c = row["trace"][2*i-3+seat]
                    values.append([b[1]-b[0], d[0]-d[1], h[1]-h[0], d[0]-c[0], d[1]-c[1], c[0], c[1]])
                print(start,i,seat,[round(mean(x),3) for x in zip(*values)])


if __name__ == "__main__":
    report(Path(sys.argv[1]))
