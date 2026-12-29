"""Score held-out probabilities without treating timeouts as losses."""
from pathlib import Path
from statistics import mean
from math import log
import sys
from early_summary import read


def report(root):
    rows = read(root/"hold115701.log")
    assert len(rows) == 192
    for stem in ("lead114301","lead114401","cross115001",None):
        batch = read(root/(stem+".log")) if stem else rows
        if stem:
            assert all(rows[k]["y"] == {"win":1,"loss":0,"open":-1}[r["result"]]
                       for k,r in batch.items())
        done = [rows[k] for k in batch if rows[k]["y"] >= 0]
        print(stem,len(done),"open",len(batch)-len(done))
        for fn in (lambda p,y:(p-y)**2,lambda p,y:-log(p if y else 1-p)):
            print([round(mean(fn(r["prob"][i],r["y"]) for r in done),5) for i in range(4)])


if __name__ == "__main__":
    report(Path(sys.argv[1]))
