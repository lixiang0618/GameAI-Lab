"""Compare matched opening windows. Positive HP margin means more damage dealt."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys


def features(trace):
    attacks = [a for a in trace if a[2] == "attack"]
    first = attacks[0][0]
    assert first + 2 < 20
    buys = [a for a in trace if a[2] == "buy" and a[0] < first]
    spend = [sum(a[4] for a in buys if a[1] == j) for j in (0, 1)]
    window = [a for a in attacks if a[0] <= first + 2]
    assert all(min(a[3]) >= 0 for a in attacks)
    margin = sum(a[3][1]-a[3][0] for a in window)
    kills = sum(1 if side else -1 for a in window for side, _ in a[4])
    return [first, int(attacks[0][1] == 0), *spend, margin, kills], buys


def report(path):
    lines = Path(path).read_text().splitlines()
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    assert "COMPLETE" in lines
    assert sorted((r["seed"], r["seat"]) for r in rows) == [
        (s, p) for s in range(113401, 113417) for p in (1, 2)]
    print(Counter((r["seat"], r["result"]) for r in rows))
    for seat in (1, 2):
        for result in ("all", "win", "loss"):
            group = [features(r["trace"]) for r in rows if r["seat"] == seat
                     and result in ("all", r["result"])]
            if group:
                print(seat, result, len(group),
                      [round(mean(c), 2) for c in zip(*(v for v, _ in group))],
                      [Counter(a[3] for _, b in group for a in b if a[1] == j)
                       for j in (0, 1)])


if __name__ == "__main__":
    report(sys.argv[1])
