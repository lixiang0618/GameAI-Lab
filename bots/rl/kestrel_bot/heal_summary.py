"""Aggregate completed paired logs by outcome and round, retaining denominators."""
from collections import Counter
import json
from pathlib import Path
import sys


def report(path):
    lines = Path(path).read_text().splitlines()
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    expected = [(s, p) for s in range(113201, 113217) for p in (1, 2)]
    assert "COMPLETE" in lines
    assert [(r["seed"], r["seat"]) for r in rows] == expected
    print(Counter((r["seat"], r["result"]) for r in rows))
    for r in rows:
        keys = [(a[0], a[1]) for a in r["trace"]]
        assert len(keys) == len(set(keys))
        for _, _, units, injured, clerics, offered, used, actions, gain in r["trace"]:
            assert 0 <= used <= offered <= clerics <= units and injured <= units
            assert actions >= used and gain >= 0
    for group in ("all", "win", "loss", "open"):
        games = [r for r in rows if group == "all" or r["result"] == group]
        for start in range(0, 80, 20):
            for side in (0, 1):
                data = [a[2:] for r in games for a in r["trace"]
                        if start <= a[0] < start+20 and a[1] == side]
                if not data:
                    continue
                totals = list(map(sum, zip(*data)))
                units, injured, clerics, offered, used, actions, gain = totals
                ratios = [a/b if b else None for a, b in (
                    (clerics, len(data)), (offered, clerics), (used, offered),
                    (gain, actions), (gain, len(games)))]
                print(group, start, side, len(data), totals, "unused", offered-used,
                      [round(x, 3) if x is not None else None for x in ratios])


if __name__ == "__main__":
    report(sys.argv[1])
