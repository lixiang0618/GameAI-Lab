"""Conditional outcomes after an observed early HQ contact."""
import json
from collections import Counter, defaultdict
from statistics import median
from replay108501_review import ROOT


def review():
    tails = ROOT / "test108701"
    unseen = set(tails.glob("*.json"))
    assert len(unseen) == 76
    counts = defaultdict(Counter)
    gaps = defaultdict(list)
    for seed in range(108601, 108665):
        for seat in (1, 2):
            for opp in ("K", "B"):
                stem = f"{seed}-{seat}-{opp}"
                games = json.loads((ROOT / "test108601" / (stem + ".json")).read_text())
                for model, game in games.items():
                    first = next((t for t in game["turns"] if t["enemy"] == 0), None)
                    if first is None:
                        continue
                    if game["reason"] == "cut":
                        path = tails / f"{stem}-{model}.json"
                        unseen.remove(path)
                        end = json.loads(path.read_text())
                        assert end["turns"] == game["turns"] and end["steps"] >= game["steps"]
                        game = end
                    counts[opp, model][game["result"], game["reason"]] += 1
                    gaps[opp, game["result"]].append(game["steps"] - first["steps"])
    assert not unseen and sum(map(sum, (c.values() for c in counts.values()))) == 111
    for key, value in counts.items():
        print(key, value)
    for key, values in gaps.items():
        print(key, len(values), median(values), "within 512", sum(v <= 512 for v in values))


if __name__ == "__main__":
    review()
