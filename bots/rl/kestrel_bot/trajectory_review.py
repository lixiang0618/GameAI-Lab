"""Paired valley/K closing diagnostics, from the repository root."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median


def review(first):
    trial = {80501: 78301, 80601: 78601}[first]
    root = Path(f"outputs/kestrel/ccnu/test{first}")
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text().splitlines()
    assert len(list(root.glob("*.json"))) == 64
    paths = ["defense6412/control_v1/step3323904.pt"] + [
        f"cap79101/{trial}/step{i}.pt"
        for i in (3364864, 3405824, 3446784, 3487744, 3569664)]
    rows = []
    for seed in range(first, first + 32):
        for seat in (1, 2):
            data = json.loads((root / f"{seed}-valley-{seat}.json").read_text())
            games = data["games"]
            assert data["board"] == "valley" and set(games) == set(paths)
            assert all((g["seed"], g["seat"], g["opponent"]) == (seed, seat, "K")
                       for g in games.values())
            rows.append([games[path] for path in paths])
    for path, games in zip(paths, zip(*rows)):
        steps = [g["decisions"] for g in games]
        print(path, Counter(g["result"] for g in games), median(steps),
              "over4096/8192", sum(x > 4096 for x in steps), sum(x > 8192 for x in steps),
              "new/cleared vs parent", sum(r[0]["decisions"] <= 4096 < x for r,x in zip(rows,steps)),
              sum(x <= 4096 < r[0]["decisions"] for r,x in zip(rows,steps)))


if __name__ == "__main__":
    review(int(sys.argv[1]))
