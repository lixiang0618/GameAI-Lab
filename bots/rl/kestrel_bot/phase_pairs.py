"""Paired full-round differences. One independent unit per swap seed."""
from statistics import mean, stdev
from math import sqrt
from pathlib import Path
import sys
from early_summary import read


def diff(snapshot, seat):
    _, _, b, d, h, c = snapshot
    i, j = seat-1, 2-seat
    buys = b[i]-b[j]
    kills = (d[j]-c[j])-(d[i]-c[i])
    counter = c[i]-c[j]
    live = (b[i]-d[i])-(b[j]-d[j])
    assert live == buys+kills-counter
    return buys, kills, counter, live, h[i]-h[j]


def report(path):
    rows = read(path)
    seeds = [s for start in (114301,114401) for s in range(start,start+32)]
    assert set(rows) == {(s,p) for s in seeds for p in (1,2)}
    for t in (5,10,20):
        pairs = []
        for seed in seeds:
            snapshots = [rows[seed,p]["trace"][2*t-1] for p in (1,2)]
            assert all(x[:2] == [t,2] for x in snapshots)
            pairs.append([mean(v) for v in zip(diff(snapshots[0],1),diff(snapshots[1],2))])
        for name, v in zip(("buys","kills","counter_deaths","live","hp"),zip(*pairs)):
            m = mean(v)
            half = 1.99834*stdev(v)/sqrt(len(v))  # t(63), two-sided 95%
            print(t,name,*(round(n,3) for n in (mean(v[:32]),mean(v[32:]),m,m-half,m+half)))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
