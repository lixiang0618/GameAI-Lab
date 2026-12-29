"""Audit the frozen pilot, counting unfinished games separately."""
from collections import Counter
import json
from pathlib import Path
import sys


def report(path):
    lines = path.read_text().splitlines()
    assert "COMPLETE" in lines and any(line.startswith("CHECK ") for line in lines)
    games = [json.loads(line) for line in lines if line.startswith("{")]
    results = {(r["seed"],r["seat"]):r["result"] for r in games}
    assert len(games) == 16 and set(results) == {
        (s,p) for s in range(115801,115809) for p in (1,2)}
    for r in games:
        assert 0 <= r["changed"] <= r["calls"] <= 128
        assert 1 <= r["depth"] <= 8
        assert r["result"] in ("win","loss","open","draw")
        if r["result"] == "open":
            assert max(r["moves"]) == 8192
    print(Counter(results.values()))
    print(Counter((p,r) for (s,p),r in results.items()))
    print(Counter((results[s,1],results[s,2]) for s in range(115801,115809)))
    for key in ("calls","changed","swaps","seconds"):
        print(key,sum(r[key] for r in games))
    print("moves",sum(sum(r["moves"]) for r in games))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
