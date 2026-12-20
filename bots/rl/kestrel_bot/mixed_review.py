"""Compare frozen PPO branches on matched K games."""
from collections import Counter
from itertools import product
from pathlib import Path
import json


def review(first=63301):
    boards = ("valley", "forward", "open")
    root = Path("outputs/kestrel/ccnu")
    for temp in (1.0, 0.8):
        rows = []
        for folder, branch in (("fresh", "streams"), ("mixed", "mixed")):
            games = []
            for board, seed, seat in product(boards, range(first, first+8), (1, 2)):
                p = root / f"{folder}{first}" / f"{board}-{seed}-{seat}-{temp}.json"
                g = json.loads(p.read_text())
                expected = dict(board=board, seed=seed, seat=seat, temp=temp, opponent="K",
                                checkpoint=f"{branch}6492/batch2048/step3364864.pt",
                                base=seed*100 + boards.index(board)*10 + seat*2)
                if any(g[k] != v for k, v in expected.items()) or g["decisions"] > 16384:
                    raise ValueError(p)
                games.append(g)
            print(temp, branch, "attacked", sum(bool(g["hq_turns"]) for g in games),
                  Counter((g["board"], g["seat"], g["reason"]) for g in games if g["result"] != "win"))
            for cap in (4096, 8192, 16384):
                print(cap, Counter(g["result"] if g["decisions"] <= cap else "open" for g in games))
            print(200, Counter(g["result"] if g["completed_rounds"] < 200 else "open" for g in games))
            rows.append(games)
        for cap in (4096, 16384):
            print(cap, Counter(tuple(g["result"] if g["decisions"] <= cap else "open"
                                     for g in pair) for pair in zip(*rows, strict=True)))


if __name__ == "__main__":
    review()
