"""Validate paired policy comparisons including decision-normalized wall time."""
from collections import Counter
from itertools import product
import json
from pathlib import Path


def review(first=63401, opponent="K"):
    root = Path(f"outputs/kestrel/ccnu/blend{first}")
    boards = ("valley", "forward", "open")
    paths = [f"{name}6492/batch2048/step3364864.pt" for name in ("streams", "mixed")]
    rows = []
    assert len(list(root.glob("*.json"))) == 144
    for model in ("streams", "mixed", "blend"):
        games = []
        for board, seed, seat in product(boards, range(first, first+8), (1, 2)):
            p = root / f"{board}-{seed}-{seat}-{model}.json"
            g = json.loads(p.read_text())
            expected = dict(board=board, seed=seed, seat=seat, opponent=opponent, model=model,
                            paths=paths, base=seed*100 + boards.index(board)*10 + seat*2)
            if any(g[k] != v for k, v in expected.items()) or not 0 < g["decisions"] <= 16384:
                raise ValueError(p)
            games.append(g)
        print(model, "attacked", sum(bool(g["hq_turns"]) for g in games),
              "ms", 1000*sum(g["seconds"] for g in games)/sum(g["decisions"] for g in games),
              Counter(g["reason"] for g in games if g["result"] != "win"))
        for cap in (4096, 8192, 16384):
            print(cap, Counter(g["result"] if g["decisions"] <= cap else "open" for g in games))
        print(200, Counter(g["result"] if g["completed_rounds"] < 200 else "open" for g in games))
        print(Counter((g["board"], g["seat"]) for g in games if g["result"] != "win"))
        rows.append(games)
    print(Counter(tuple(g["result"] for g in triple) for triple in zip(*rows, strict=True)))


if __name__ == "__main__":
    review()
