"""Compare leader identity and conversion without discarding censored games."""
from collections import Counter
from statistics import median
from pathlib import Path
import sys
from early_summary import read
from lead_summary import classify


def report(path):
    rows = read(path)
    assert len(rows) == 128
    # Each handoff advances time by one half-round, including seat two to one.
    for mode in ("after", "round"):
        gaps = []
        for row in rows.values():
            found = row["found"]
            if mode not in found or found[mode][1] != found["before"][1]:
                continue
            t, p, *_ = found["before"]
            u, q, *_ = found[mode]
            gaps.append((2*t+p-1 - (2*u+(q if mode == "after" else 2)))/2)
        if gaps:
            print(mode, "same leader, median lag, min/max, >=10 rounds",
                  len(gaps), median(gaps), min(gaps), max(gaps), sum(x >= 10 for x in gaps))
    for first in (114301, 114401):
        base = read(path.with_name(f"lead{first}.log"))
        assert set(base) == {(s,p) for s in range(first,first+32) for p in (1,2)}
        for key, ref in base.items():
            row = rows[key]
            assert all(row[k] == ref[k] for k in ("moves","end","reason","result"))
            assert row["found"]["before"][1] == ref["leader"]
        for mode in ("before", "after", "round"):
            seats, outcomes, by_model = Counter(), Counter(), Counter()
            for key, ref in base.items():
                event = rows[key]["found"].get(mode)
                leader = None
                if event:
                    t, leader, n, enemy = event
                    assert n >= max(enemy+10, 2*enemy) and enemy > 0 and 0 <= t <= ref["end"]
                seats[leader] += 1
                if leader == ref["seat"]:
                    by_model[leader] += 1
                outcomes[classify(dict(ref, leader=leader))] += 1
            changed = sum(rows[k]["found"].get(mode,[0,None])[1] != r["leader"]
                          for k,r in base.items())
            print(first, mode, seats, outcomes, by_model, "changed/missing", changed)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
