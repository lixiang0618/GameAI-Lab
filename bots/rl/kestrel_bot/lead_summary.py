"""Keep non-triggering games and incomplete response windows in the denominator."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


def classify(row):
    leader, seat, outcome = row["leader"], row["seat"], row["result"]
    if leader is None:
        return "no_trigger"
    if outcome in ("draw", "open"):
        return outcome
    return "converted" if (leader == seat) == (outcome == "win") else "reversed"


def report(path):
    first = int(Path(path).stem.removeprefix("lead").removeprefix("cross"))
    lines = Path(path).read_text().splitlines()
    assert "COMPLETE" in lines
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    assert sorted((r["seed"], r["seat"]) for r in rows) == [
        (s, p) for s in range(first, first+32) for p in (1, 2)]
    print(Counter((r["seat"], r["result"]) for r in rows))
    print(Counter(classify(r) for r in rows))
    print("seat, leader", Counter((r["seat"], r["leader"]) for r in rows))
    print("paired leaders", Counter(tuple(r["leader"] for r in sorted(rows, key=lambda x: x["seat"])
                                          if r["seed"] == seed) for seed in range(first, first+32)))
    groups = defaultdict(Counter)
    for r in rows:
        tr, p = r["trace"], r["leader"]
        assert bool(tr) == (p is not None)
        assert max(r["moves"]) <= 8192
        if r["result"] == "open":
            assert max(r["moves"]) == 8192
        if not tr:
            continue
        x = tr[0]
        assert x["n"] >= max(x["enemy"]+10, 2*x["enemy"]) and x["enemy"] > 0
        assert len(tr) <= 20 and all(a["complete"] for a in tr[:-1])
        for i, a in enumerate(tr):
            assert a["p"] == (p if i%2 == 0 else 3-p)
            assert 0 <= a["used"] <= a["offered"] <= a["n"]
        c = groups[classify(r), p == r["seat"]]
        c.update(games=1, units=x["n"], enemy=x["enemy"], used=x["used"],
                 offered=x["offered"], full_window=int(len(tr)==20 and tr[-1]["complete"]))
        for a, b in zip(tr[::2], tr[1::2]):
            if b["complete"]:
                c.update(pairs=1, pair_units=a["n"], pair_used=a["used"],
                         pair_offered=a["offered"], enemy_buys=b["buys"])
    for key, c in groups.items():
        print(key, dict(c))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
