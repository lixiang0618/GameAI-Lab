"""Summarize only complete paired exposure logs."""
from collections import Counter
import json
from pathlib import Path
import sys


def summarize(path):
    lines = Path(path).read_text().splitlines()
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    names = ("K", "B", "1815552", "3241984")
    expected = [(seed, seat, name) for seed in range(112901, 112909)
                for name in names for seat in (1, 2)]
    assert "COMPLETE" in lines
    assert [(r["seed"], r["seat"], r["enemy"]) for r in rows] == expected
    for name in (*names, "all"):
        group = [r for r in rows if name == "all" or r["enemy"] == name]
        sums, games = Counter(), Counter()
        for r in group:
            counts = r["counts"]
            assert counts.get("winning", 0) <= counts.get("legal", 0) <= counts.get("contact", 0) <= counts["steps"]
            sums.update(counts)
            games.update(k for k, v in counts.items() if v)
        print(name, Counter(r["outcome"] for r in group), sums, games)


if __name__ == "__main__":
    summarize(sys.argv[1])
