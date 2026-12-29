"""Validate D431 traces and count moves, including repeated moves after haste."""
from collections import Counter
import json
from pathlib import Path
import sys


def read(path):
    lines = path.read_text().splitlines()
    assert "COMPLETE" in lines
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    assert sorted(r["seed"] for r in rows) == [113408, 113411, 113412]
    return {r["seed"]: r for r in rows}


def report(path):
    baseline = read(path.with_name("contact113702.log"))
    results = read(path)
    for capped in (True, False):
        total = Counter()
        for seed, row in results.items():
            assert [x[:-1] for x in row["trace"]] == baseline[seed]["trace"]
            p = row["moves"].index(8192)+1
            turns = [x for x in row["trace"] if (x[1] == p) == capped]
            assert len(turns) == 20
            tally = Counter()
            for x in turns:
                tally.update(x[-1])
            tally["moves"] = sum(tally[k] for k in ("ready", "alternative", "none"))
            print(seed, capped, tally)
            total.update(tally)
        print("total", capped, total)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
