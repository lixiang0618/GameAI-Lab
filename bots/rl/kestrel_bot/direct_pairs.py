"""Paired frozen cohorts. Zero denotes an unresolved game, never a draw."""
from collections import Counter
from pathlib import Path
import sys
from early_summary import read
from lead_pairs import paired
from lead_summary import classify


def winner(r):
    return {"win": r["seat"], "loss": 3-r["seat"], "open": 0}[r["result"]]


def report(root):
    rows = {}
    for file, first in (("lead114301",114301), ("lead114401",114401), ("cross115001",115001)):
        batch = read(root/(file+".log"))
        assert set(batch) == {(s,p) for s in range(first,first+32) for p in (1,2)}
        assert not rows.keys() & batch.keys()
        for key,r in batch.items():
            x = r["trace"][0]
            assert x["p"] == r["leader"] and x["n"] >= max(2*x["enemy"], x["enemy"]+10)
            assert max(r["moves"]) <= 8192
            if not winner(r):
                assert max(r["moves"]) == 8192
        rows.update(batch)
    print("seat/result", Counter((p,r["result"]) for (_,p),r in rows.items()))
    print("seat/new leads", Counter((p,p==r["leader"]) for (_,p),r in rows.items()))
    print("new leads/conversion",Counter((p==r["leader"],classify(r)) for (_,p),r in rows.items()))
    for label, fn in (("leader",lambda r:r["leader"]), ("winner",winner)):
        counts = Counter(tuple(fn(rows[s,p]) for p in (1,2)) for s,k in rows if k == 1)
        assert sum(counts.values()) == 96
        print(label, counts)
        for name, a, b in (("seat", (1,1),(2,2)), ("model",(1,2),(2,1))):
            print(name,counts[a],counts[b],paired(counts[a],counts[b]))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
