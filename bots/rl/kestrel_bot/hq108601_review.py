"""Compare frozen early HQ contacts. Cut prefixes have unknown outcomes."""
import json
from collections import Counter
from statistics import median
from replay108501_review import ROOT, report


def review():
    root = ROOT / "test108601"
    assert len(list(root.glob("*.json"))) == 256
    for opponent in ("K", "B"):
        for model in ("hq107701", "hq108101"):
            first, reasons, seats = [], Counter(), Counter()
            for seed in range(108601, 108665):
                for seat in (1, 2):
                    game = json.loads((root / f"{seed}-{seat}-{opponent}.json").read_text())[model]
                    turns = game["turns"]
                    assert all(t["rounds"] <= 30 for t in turns)
                    hits = [t for t in turns if t["enemy"] == 0]
                    lost = game["reason"] == "hq_capture" and game["result"] == "loss"
                    assert not lost or hits
                    if hits:
                        first.append(hits[0])
                        reasons[game["reason"], game["result"]] += 1
                        seats[seat, lost] += 1
            print(opponent, model, reasons, seats)
            report(first)
            print("initial durability", median(t["durability"] for t in first),
                  Counter(t["durability"] for t in first))


if __name__ == "__main__":
    review()
