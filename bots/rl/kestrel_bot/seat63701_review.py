"""Audit paired seat outcomes with matched policy sampling seeds."""
from collections import Counter
from itertools import product
from statistics import median
from pathlib import Path
import json


def review(first=63701):
    root = Path(f"outputs/kestrel/ccnu/seat{first}")
    boards = ("valley", "forward", "open")
    assert len(list(root.glob("*.json"))) == 96
    games = {}
    for b, seed, r, seat in product(boards, range(first, first+8), (1, 2), (1, 2)):
        g = json.loads((root / f"{b}-{seed}-{seat}-{r}.json").read_text())
        assert (g["board"], g["seed"], g["seat"], g["replicate"]) == (b, seed, seat, r)
        assert g["base"] == seed*100 + boards.index(b)*10 + r*2
        assert g["paths"] == ["streams6492/batch2048/step3364864.pt", "control_v1/step3241984.pt"]
        assert max(g["moves"]) <= 16384 and g["round"] == g["position"]["rounds"] + 1
        games[b, seed, r, seat] = g
    for seat in (1, 2):
        rows = [g for g in games.values() if g["seat"] == seat]
        print(seat, "HQ", sum(bool(g["hq_turns"]) for g in rows), Counter(g["reason"] for g in rows))
        for cap in (4096, 8192, 16384):
            print(cap, Counter(g["result"] if max(g["moves"]) <= cap else "open" for g in rows))
        print(200, Counter(g["result"] if g["round"] <= 200 else "open" for g in rows))
        for key in ("board", "replicate"):
            print(Counter(g[key] for g in rows if g["result"] == "win"))
        late = [g for g in rows if max(g["moves"]) > 4096]
        frames = [max((t for t in g["trace"] if max(t["moves"]) <= 4096),
                      key=lambda t: sum(t["moves"])) for g in late]
        if late:
            print("late", Counter(g["result"] for g in late), median(g["round"] for g in late),
                  *(median(t[k][0]-t[k][1] for t in frames) for k in ("units", "hp")))
    print("seat pairs", Counter((g["result"], games[b, s, r, 2]["result"])
                                for (b, s, r, p), g in games.items() if p == 1))
    print("rng pairs", Counter((g["result"], games[b, s, 2, p]["result"])
                               for (b, s, r, p), g in games.items() if r == 1))


if __name__ == "__main__":
    review()
