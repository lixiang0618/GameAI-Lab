from collections import Counter
from itertools import product
import json
from pathlib import Path


def review(first):
    root = Path("outputs/kestrel/ccnu/fresh63301" if first == 63301 else f"outputs/kestrel/ccnu/knight{first}")
    rows = []
    boards = ("valley", "forward", "open")
    for temp in (1.0, 0.8):
        games = []
        for board, seed, seat in product(boards, range(first, first+8), (1, 2)):
            path = root / f"{board}-{seed}-{seat}-{temp}.json"
            g = json.loads(path.read_text())
            expected = dict(board=board, seed=seed, seat=seat, temp=temp, opponent="K",
                            checkpoint="streams6492/batch2048/step3364864.pt",
                            base=seed*100 + boards.index(board)*10 + seat*2)
            if any(g[k] != v for k, v in expected.items()) or g["decisions"] > 16384:
                raise ValueError(path)
            if g["result"] != "win" or g["decisions"] > 4096:
                print(path.name, g["reason"], g["decisions"], g["position"])
            games.append(g)
        for cap in (4096, 8192, 16384):
            print(temp, cap, Counter(g["result"] if g["decisions"] <= cap else "open" for g in games))
        print(200, Counter(g["result"] if g["completed_rounds"] < 200 else "open" for g in games))
        print(Counter((g["seat"], g["result"]) for g in games))
        rows.append([g["result"] for g in games])
    if len(list(root.glob("*.json"))) != 96:
        raise ValueError(root)
    print(Counter(zip(*rows, strict=True)))


if __name__ == "__main__":
    review(63201)
