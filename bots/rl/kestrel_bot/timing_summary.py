"""Compare leader identity and conversion without discarding censored games."""
from collections import Counter
from pathlib import Path
import sys
from early_summary import read
from lead_summary import classify


def report(path):
    rows = read(path)
    assert len(rows) == 128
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
