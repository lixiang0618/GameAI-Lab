"""Partition out-of-range unit-turns without extrapolating beyond the window."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from capacity_summary import read


def split(gaps, at_end):
    first = next((i for i, g in enumerate(gaps) if g <= 0), None)
    if first is None:
        return Counter({"censored" if at_end else "disappeared": len(gaps)})
    return Counter(before=first, again=sum(g > 0 for g in gaps[first:]))


def report(path):
    groups = defaultdict(Counter)
    for seed, row in read(path).items():
        units = defaultdict(list)
        start = row["trace"][0][0]
        for t, p, n, troop in row["trace"]:
            if row["moves"][p-1] == 8192:
                assert n == len(troop)
                for uid, kind, gap, *_ in troop:
                    units[uid].append((t, kind, gap))
        for history in units.values():
            t, kind, _ = history[0]
            assert all(x[:2] == (t+i, kind) for i, x in enumerate(history))
            gaps = [x[2] for x in history]
            counts = split(gaps, history[-1][0] == start+19)
            assert sum(counts.values()) == sum(g > 0 for g in gaps)
            for key in (seed, kind, "all", "initial" if t == start else "later"):
                groups[key].update(counts)
    assert sum(groups["all"].values()) == 1892
    for key, c in groups.items():
        print(key, *[c[k] for k in ("before", "again", "censored", "disappeared")])


if __name__ == "__main__":
    report(Path(sys.argv[1]))
