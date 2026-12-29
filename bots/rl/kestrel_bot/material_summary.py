"""Material and reversals at fixed round boundaries, from candidate perspective."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys


def gap(frame, key="hp"):
    a, b = frame[key]
    return a-b


def report(path, first, pairs):
    lines = Path(path).read_text().splitlines()
    games = [json.loads(l) for l in lines if l.startswith("{")]
    assert "COMPLETE" in lines
    assert [(g["seed"], g["seat"]) for g in games] == [
        (seed, seat) for seed in range(first, first+pairs) for seat in (1, 2)]
    for g in games:
        assert [f["rounds"] for f in g["trace"]] == list(range(len(g["trace"])))
    print("pairs", Counter((a["result"], b["result"]) for a, b in zip(games[::2], games[1::2])))
    for result in ("win", "loss", "open"):
        group = [g["trace"] for g in games if g["result"] == result]
        if not group:
            continue
        print(result, len(group), "median trace length", median(map(len, group)))
        for t in (10, 20, 40, 60, 80, 100, 120, 160):
            at = [r[t] for r in group if len(r) > t]
            if at:
                print(t, len(at), "median HP,units", median(map(gap, at)),
                      median(gap(f, "units") for f in at), "ahead", sum(gap(f)>0 for f in at))
        for sign in (1, -1):
            first_hit = [next((i for i, f in enumerate(r) if sign*gap(f)>=50), None) for r in group]
            observed = [t for t in first_hit if t is not None]
            print(sign*50, "ever", len(observed), "median first", median(observed) if observed else None)


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
