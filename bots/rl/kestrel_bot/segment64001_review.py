"""Measure how much of each rollout precedes a terminal in the same GAE segment."""
from collections import Counter
import json
from pathlib import Path


def coverage(arm):
    root = Path("outputs/kestrel/ccnu") / arm / "batch2048"
    rows = list(map(json.loads, (root / "metrics.jsonl").read_text().splitlines()))
    ages = [0]*4
    steps = direct = weight = 0
    results = Counter()
    for j, row in enumerate(rows):
        h = row.get("horizon", 512)
        assert row["steps"] == 3323904 + (j+1)*2048 and len(row["lanes"])*h == 2048
        assert row["first"] == (j*row["width"]) % 4
        for i, lane in enumerate(row["lanes"], row["first"]):
            remaining = h
            for g in lane["completed"]:
                n = g["age"] - ages[i]
                assert 0 < n <= remaining
                direct += n
                weight += (1-.995**n)/.005
                remaining -= n
                ages[i] = 0
                results[g["result"]] += 1
            ages[i] += remaining
            assert ages[i] == (lane["age"] if lane["cut"] else 0)
            steps += h
    print(arm, steps, direct, round(weight, 2), results)


if __name__ == "__main__":
    coverage("streams6492")
    coverage("balanced63901")
    coverage("segment64001")
