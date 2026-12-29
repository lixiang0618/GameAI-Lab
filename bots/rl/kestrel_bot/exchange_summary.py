"""Compare realized damage and death rates on shared attacker-type/HP strata."""
from collections import defaultdict
from pathlib import Path
import sys
from early_summary import read


def report(root):
    rows = read(root/"exchange115301.log")
    ref = read(root/"risk115201.log") | read(root/"risk115202.log")
    assert len(rows) == 192 and rows.keys() == ref.keys()
    table = defaultdict(lambda: [[0]*5 for _ in range(2)])
    for key,r in rows.items():
        assert all(r[k] == v for k,v in ref[key].items())
        deaths, counters = r["trace"][-1][3::2]
        for p in (1,2):
            events = [e for e in r["events"] if e[0] == p]
            assert len(events) == r["attacks"][p-1]
            assert sum(e[3] == e[6] for e in events) == counters[p-1]
            assert sum(e[5] == e[7] for e in events) == deaths[2-p]-counters[2-p]
            for _,t,kind,hp,target,thp,lost,dealt in events:
                for group in ("all", kind, (kind,hp)):
                    v = table[group][int(p != r["seat"])]
                    for i,n in enumerate((1,lost==hp,dealt==thp,lost,dealt)):
                        v[i] += n
    print("attacks deaths kills lost dealt")
    shared = []
    for k,(a,b) in table.items():
        if not isinstance(k,tuple) or a[1]+b[1] >= 5:
            print(k,a,b)
        if isinstance(k,tuple) and min(a[0],b[0]):
            shared.append((a,b))
    print("shared", [sum(x[i][0] for x in shared) for i in (0,1)])
    for i in range(1,5):
        weight = sum(a[0]+b[0] for a,b in shared)
        print(i,sum((a[0]+b[0])*(a[i]/a[0]-b[i]/b[0]) for a,b in shared)/weight)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
