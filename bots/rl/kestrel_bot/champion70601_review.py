"""Champion development diagnostics. Only score complete 24-game seed blocks."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

BOARDS = ("valley", "forward", "open")
MODELS = ("control", "mixk")
OPPONENTS = ("champion", "old")


def report(root, partial=False):
    games = []
    for seed in range(70601, 70621):
        block = []
        for board, opp, seat, model in product(BOARDS, OPPONENTS, (1, 2), MODELS):
            path = root / f"{board}-{seed}-{opp}-{seat}-{model}.json"
            if not path.exists():
                if not partial:
                    raise FileNotFoundError(path)
                break
            g = json.loads(path.read_text())
            assert (g["seed"], g["board"], g["opponent"], g["seat"], g["model"]) == (seed, board, opp, seat, model)
            assert g["base"] == seed*100 + BOARDS.index(board)*10
            assert g["paths"][opp] == ("slow/step1815552.pt" if opp == "champion" else "control_v1/step3241984.pt")
            assert g["paths"][model] == ("long65401" if model == "control" else "mixk70001") + "/batch2048/step3569664.pt"
            block.append(g)
        else:
            games.extend(block)
    print("complete games", len(games), "files", len(list(root.glob("*.json"))))
    for opp, first in product(OPPONENTS, MODELS):
        paired = {(g["seed"], g["board"], g["seat"], g["model"]): g
                  for g in games if g["opponent"] == opp}
        late_results = Counter()
        for (seed, board, seat, model), g in paired.items():
            if model == first and g["result"] == "win" and max(g["moves"]) <= 4096:
                other = paired[seed, board, seat, MODELS[1 - MODELS.index(first)]]
                if max(other["moves"]) > 4096:
                    late_results[other["result"]] += 1
        print(opp, first, "won by 4096, other late", late_results)
    for opp, model in product(OPPONENTS, MODELS):
        group = [g for g in games if g["opponent"] == opp and g["model"] == model]
        for board, seat in [(None, None), *product(BOARDS, (1, 2))]:
            rows = [g for g in group if not board or (board, seat) == (g["board"], g["seat"])]
            windows = []
            for limit in (4096, 8192, 200, None):
                c = Counter()
                for g in rows:
                    count = g["round"] if limit == 200 else max(g["moves"])
                    c["open" if limit and count > limit else g["result"]] += 1
                windows.append(tuple(c[k] for k in ("win", "loss", "open")))
            print(opp, model, board, seat, windows)
        late = Counter()
        for g in group:
            if max(g["moves"]) > 4096:
                snap = max((v for v in g["trace"] if max(v["moves"]) <= 4096),
                           key=lambda v: sum(v["moves"]))
                a, b = snap["hp"]
                late[(a > b) - (a < b), g["result"]] += 1
        print("late HP sign, result", late)


if __name__ == "__main__":
    import sys
    report(Path("outputs/kestrel/ccnu") / ("part70601" if "--partial" in sys.argv else "") / "test70601", partial="--partial" in sys.argv)
