"""Check matched ordering experiments with separate policy RNGs."""
from collections import Counter
from itertools import product
import json
from pathlib import Path


def review(first):
    root = Path(f"outputs/kestrel/ccnu/independent{first}")
    boards = ("valley", "forward", "open")
    arms = ["streams6492/batch2048/step3364864.pt", "control_v1/step3241984.pt"]
    results = []
    for sort in (True, False):
        games = []
        for board, seed, seat in product(boards, range(first, first+8), (1, 2)):
            path = root / f"{board}-{seed}-{seat}-{sort}.json"
            g = json.loads(path.read_text())
            expected = dict(board=board, seed=seed, seat=seat, sort_edges=sort, checkpoints=arms,
                            base=seed*100 + boards.index(board)*10 + seat*2)
            if any(g[k] != v for k, v in expected.items()) or max(g["moves"]) > 16384:
                raise ValueError(path)
            if len(g["errors"]) != 2 or not all(0 <= v < 1e-5 for v in g["errors"]):
                raise ValueError(path)
            if max(g["moves"]) > 8192:
                p = [t for t in g["trace"] if max(t["moves"]) <= 8192][-1]
                print(path.name, p, g["position"], g["result"])
            games.append(g)
        print(sort, max(max(g["errors"]) for g in games))
        for cap in (4096, 8192, 16384):
            print(cap, Counter(g["result"] if max(g["moves"]) <= cap else "open" for g in games))
        print(200, Counter(g["result"] if g["position"]["rounds"] < 200 else "open" for g in games))
        for k in ("seat", "board", "reason"):
            print(Counter((g[k], g["result"]) for g in games))
        results.append([g["result"] for g in games])
    if len(list(root.glob("*.json"))) != 96:
        raise ValueError(root)
    print(Counter(zip(*results, strict=True)))


if __name__ == "__main__":
    review(62601)
    if Path("outputs/kestrel/ccnu/independent62501").exists():
        review(62501)
