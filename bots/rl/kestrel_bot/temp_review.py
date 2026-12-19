"""Check matched temperature experiments with separate policy RNGs."""
from collections import Counter
from itertools import product
import json
from pathlib import Path


def review(first, paired=False):
    root = Path("outputs/kestrel/ccnu") / ("paired63101" if paired else f"temp{first}")
    boards = ("valley", "forward", "open")
    arms = ["streams6492/batch2048/step3364864.pt", "mixed6492/batch2048/step3364864.pt" if first in (62901, 63001) else "control_v1/step3241984.pt"]
    results = []
    for temp in (1.0, 0.8):
        games = []
        for board, seed, seat in product(boards, range(first, first+8), (1, 2)):
            path = root / f"{board}-{seed}-{seat}-{temp}.json"
            g = json.loads(path.read_text())
            expected = dict(board=board, seed=seed, seat=seat, temp=temp, checkpoints=arms,
                            base=seed*100 + boards.index(board)*10 + seat*2)
            if any(g[k] != v for k, v in expected.items()) or max(g["moves"]) > 16384:
                raise ValueError(path)
            if max(g["moves"]) > 8192:
                p = [t for t in g["trace"] if max(t["moves"]) <= 8192][-1]
                print(path.name, p, g["position"], g["result"])
            if g.get("opponent_temp", 1.0) != (0.8 if first == 63101 and not paired else 1.0):
                raise ValueError(path)
            games.append(g)
        print(temp)
        for cap in (4096, 8192, 16384):
            print(cap, Counter(g["result"] if max(g["moves"]) <= cap else "open" for g in games))
        print(200, Counter(g["result"] if g["position"]["rounds"] < 200 else "open" for g in games))
        for k in ("seat", "board", "reason"):
            print(Counter((g[k], g["result"]) for g in games))
        results.append([g["result"] for g in games])
    if len(list(root.glob("*.json"))) != 96:
        raise ValueError(root)
    print(Counter(zip(*results, strict=True)))
    return results


if __name__ == "__main__":
    review(62701)
    if Path("outputs/kestrel/ccnu/temp62801").exists():
        review(62801)
    if Path("outputs/kestrel/ccnu/temp62901").exists():
        review(62901)
    if Path("outputs/kestrel/ccnu/temp63001").exists():
        review(63001)
    if Path("outputs/kestrel/ccnu/temp63101").exists():
        cool = review(63101)
        if Path("outputs/kestrel/ccnu/paired63101").exists():
            normal = review(63101, paired=True)
            for temp, a, b in zip((1.0, 0.8), normal, cool, strict=True):
                print("opponent 1.0 to 0.8", temp, Counter(zip(a, b, strict=True)))
