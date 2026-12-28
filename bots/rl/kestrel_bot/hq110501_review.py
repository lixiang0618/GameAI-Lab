"""Descriptive paired differences on the same 28 source games."""
from statistics import median
from replay108501_review import ROOT
import json


def review():
    paths = sorted((ROOT / "test110501").glob("*.json"))
    assert len(paths) == 28
    games = []
    for path in paths:
        data = json.loads(path.read_text())
        ref = json.loads((ROOT/"test109801"/path.name).read_text())
        assert len(data) == len(ref) == 16
        assert all(k == original == bool(v) for (k, v), (original, _) in zip(data, ref))
        games.append([v for k, v in data if k])
    assert sum(map(len, games)) == 355 and all(games)
    for model in games[0][0]["0"]:
        def delta(row, i, j):
            return row[str(i)][model][j] - row[str(i+1)][model][j]
        summary = []
        for j in (0, 1):
            for i in (0, 1):
                summary.append(median(median(delta(r, i, j) for r in game) for game in games))
        gaps = [r["0"][model][2] for game in games for r in game if r["0"][model][2] is not None]
        print(model, [round(x, 6) for x in summary], len(gaps), sum(v > 0 for v in gaps))


if __name__ == "__main__":
    review()
