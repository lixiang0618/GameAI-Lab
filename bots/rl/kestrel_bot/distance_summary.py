"""Distance screen for D433. Screen failures do not uniquely identify congestion."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from capacity_summary import read


def report(path):
    rows = read(path)
    baseline = read(path.with_name("capacity113901.log"))
    for capped in (True, False):
        groups = defaultdict(Counter)
        for seed, row in rows.items():
            ref = baseline[seed]
            assert row["moves"] == ref["moves"]
            assert len(row["trace"]) == len(ref["trace"]) == 40
            totals, tracked = Counter(), defaultdict(list)
            for x, y in zip(row["trace"], ref["trace"]):
                t, p, n, units = x
                assert x[:3] == y[:3] and len(units) == n
                assert len({u[0] for u in units}) == n
                assert sum(u[3] for u in units) == y[6]
                if (row["moves"][p-1] == 8192) != capped:
                    continue
                for uid, kind, gap, can, col, line in units:
                    status = "ready" if can else "far" if gap > 0 else "other"
                    totals[status] += 1
                    groups[kind][status] += 1
                    tracked[uid].append((t, gap, col, line))
            full = [a for a in tracked.values() if len(a) == 20]
            far = [a for a in full if min(v[1] for v in a) > 0]
            print(seed, capped, totals, "full/far/changed_position", len(full), len(far),
                  sum(len({v[2:] for v in a}) > 1 for a in far))
        print("total", sum(groups.values(), Counter()))
        for kind, tally in sorted(groups.items()):
            print(kind, tally)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
