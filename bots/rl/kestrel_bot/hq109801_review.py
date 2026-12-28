"""Audit paired initial Seize probabilities across archived checkpoints."""
from collections import Counter
from statistics import median
import json
from replay108501_review import ROOT


def review():
    paths = sorted((ROOT / "test109801").glob("*.json"))
    assert len(paths) == 28
    hits = []
    for path in paths:
        rows = json.loads(path.read_text())
        old = json.loads((ROOT / "test109701" / path.name).read_text())
        assert len(rows) == len(old) == 16
        for (k, state), (prior, _) in zip(rows, old):
            assert prior == k == bool(state)
            if state:
                hits.append(state)
    print(len(hits), Counter(r["player"] for r in hits), Counter(r["features"][3] for r in hits))
    for key in hits[0]["probs"]:
        values = [r["probs"][key] for r in hits]
        print(key, median(values), max(values), median(r["probs"][key]*r["choices"] for r in hits))


if __name__ == "__main__":
    review()
