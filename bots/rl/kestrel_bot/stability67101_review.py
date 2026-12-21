"""Count repeated outcomes by engine scenario, not as independent maps."""
from collections import Counter
from itertools import product
import json
from pathlib import Path


def review():
    root = Path("outputs/kestrel/ccnu")
    assert len(list((root / "test67101").glob("*.json"))) == 384
    boards = ("valley", "forward", "open")
    def outcome(g):
        return "W" if g["result"] == "win" else g["reason"]
    for opp in ("B", "K"):
        totals, repeat, losses, windows = Counter(), Counter(), Counter(), Counter()
        for seed, board, seat in product(range(66801, 66817), boards, (1, 2)):
            name = f"{board}-{seed}-{opp}-{seat}"
            games = [json.loads((root / "test66801" / f"{name}.json").read_text())]
            for i in (1, 2):
                g = json.loads((root / "test67101" / f"{name}-{i}.json").read_text())
                assert g["replica"] == i and g["base"] == seed*100 + boards.index(board)*10 + i
                games.append(g)
            for i, g in enumerate(games):
                assert (g["seed"], g["board"], g["opponent"], g["seat"]) == (seed, board, opp, seat)
                assert g["checkpoint"] == "long65401/batch2048/step3569664.pt"
                assert g["result"] in ("win", "loss")
                totals[i, outcome(g)] += 1
                if g["result"] == "loss":
                    losses[board, seat, outcome(g)] += 1
                for field, cap in (("decisions",4096), ("decisions",8192), ("round",200)):
                    windows[cap] += g[field] > cap
            labels = list(map(outcome, games))
            repeat[labels.count("hq_capture"), labels.count("W")] += 1
            if labels[0] == "hq_capture" and all(outcome(json.loads((root / f"test{x}" / f"{name}.json").read_text())) == "hq_capture" for x in (66901, 67001)):
                print(name, labels)
        print(opp, totals, repeat, losses, windows, sep="\n")


if __name__ == "__main__":
    review()
