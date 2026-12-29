"""Exact two-sided paired sign tests for first leads, one vote per seed."""
from collections import Counter
import json
from math import comb
from pathlib import Path
import sys


def paired(a, b):
    n = a+b
    return min(1., 2*sum(comb(n, i) for i in range(min(a,b)+1))/2**n)


def report(root):
    total = Counter()
    for start in (114301, 114401):
        lines = (root/f"lead{start}.log").read_text().splitlines()
        assert "COMPLETE" in lines
        rows = [json.loads(l) for l in lines if l.startswith("{")]
        data = {(r["seed"],r["seat"]): r["leader"] for r in rows}
        assert len(rows) == len(data) == 64 and set(data.values()) == {1,2}
        pairs = Counter((data[s,1], data[s,2]) for s in range(start,start+32))
        total.update(pairs)
        print(start, pairs)
    for name, a, b in (("seat1 vs seat2", (1,1), (2,2)),
                       ("3323904 vs 3241984", (1,2), (2,1))):
        print(name, total[a], total[b], paired(total[a],total[b]))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
