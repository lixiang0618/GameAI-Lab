"""Audit matched historical duels. Prefix estimates use both players' action counts."""
from collections import Counter
from itertools import product
from statistics import median
from pathlib import Path
import json


def review(first=63601):
    root = Path(f"outputs/kestrel/ccnu/history{first}")
    boards = ("valley", "forward", "open")
    assert len(list(root.glob("*.json"))) == 96
    pairs = []
    for model in ("streams", "mixed"):
        games = []
        for board, seed, seat in product(boards, range(first, first+8), (1, 2)):
            p = root / f"{board}-{seed}-{seat}-{model}.json"
            g = json.loads(p.read_text())
            assert (g["board"], g["seed"], g["seat"], g["ref"]) == (board, seed, seat, "old")
            assert g["model"] == g["label"] == model
            assert g["base"] == seed*100 + boards.index(board)*10 + seat*2
            assert g["paths"]["old"] == "control_v1/step3241984.pt"
            assert g["paths"]["mixed"] == "mixed6492/batch2048/step3364864.pt"
            assert g["paths"]["streams"] == "streams6492/batch2048/step3364864.pt"
            assert max(g["moves"]) <= 16384 and g["round"] == g["position"]["rounds"] + 1
            games.append(g)
        pairs.append([g["result"] for g in games])
        print(model, Counter((g["result"], g["reason"]) for g in games),
              "attacks on HQ", sum(bool(g["hq_turns"]) for g in games))
        for cap in (4096, 8192, 16384):
            print(cap, Counter(g["result"] if max(g["moves"]) <= cap else "open" for g in games))
        print(200, Counter(g["result"] if g["round"] <= 200 else "open" for g in games))
        for k in ("board", "seat"):
            print(Counter((g[k], g["result"]) for g in games))
        late = [g for g in games if max(g["moves"]) > 4096]
        print("late", Counter(g["result"] for g in late))
        for result in sorted({g["result"] for g in late}):
            group = [g for g in late if g["result"] == result]
            frames = [max((t for t in g["trace"] if max(t["moves"]) <= 4096),
                          key=lambda t: sum(t["moves"])) for g in group]
            print(result, "median rounds", median(g["round"] for g in group),
                  "pre-cap median leads", *(median(t[k][0]-t[k][1] for t in frames) for k in ("units", "hp")))


    print(Counter(zip(*pairs, strict=True)))


if __name__ == "__main__":
    review()
