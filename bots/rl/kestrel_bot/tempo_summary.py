"""Decompose tactical action gap symmetrically over paired complete rounds."""
from collections import Counter
import json
from pathlib import Path
import sys


def report(row):
    trace = row["trace"]
    n = sum(x[1] == 2 and x[4].get("end_turn", 0) for x in trace)
    print(row["seed"], n, row["moves"])
    totals = []
    for p in (1, 2):
        turns = [x for x in trace if x[1] == p]
        assert sum(sum(x[4].values()) for x in turns) == row["moves"][p-1]
        turns = turns[:n]
        assert [x[0] for x in turns] == list(range(n))
        assert all(x[4].get("end_turn") == 1 for x in turns)
        hist, kinds = Counter(), Counter()
        for x in turns:
            hist.update(x[5])
            kinds.update(x[4])
        units = sum(x[2] for x in turns)
        tactical = sum(int(k)*v for k, v in hist.items())
        assert tactical + kinds["create_unit"] + n == sum(kinds.values())
        totals.append((units, tactical/units, tactical))
        print(p, units, round(tactical/units, 3), tactical, hist, kinds,
              "last20", sum(x[2] for x in turns[-20:])/20,
              sum(x[3] for x in turns[-20:])/20)
    (a, x, m), (b, y, k) = totals
    size, rate = (a-b)*(x+y)/2, (x-y)*(a+b)/2
    assert abs(size+rate-(m-k)) < 1e-6
    print("gap, size, rate", m-k, round(size, 1), round(rate, 1))


if __name__ == "__main__":
    lines = Path(sys.argv[1]).read_text().splitlines()
    assert "COMPLETE" in lines
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    assert sorted(r["seed"] for r in rows) == [113408, 113411, 113412]
    for row in rows:
        report(row)
