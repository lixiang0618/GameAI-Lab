"""Paired script transfer, by opponent and independent cutoff."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import median


def review(first=64301):
    root = Path(f"outputs/kestrel/ccnu/transfer{first}")
    boards = ("valley", "forward", "open")
    opponents = ("AdvancedBot", "MasterBot", "K", "B")
    assert len(list(root.glob("*.json"))) == 192
    count = {64301: 4, 64401: 8}[first]
    for opponent in (opponents if count == 4 else opponents[2:]):
        paired = []
        for n in (20, 80):
            games = []
            for seed, board, seat in product(range(first, first+count), boards, (1, 2)):
                path = root / f"{board}-{seed}-{opponent}-{seat}-{n}.json"
                g = json.loads(path.read_text())
                expected = dict(seed=seed, board=board, seat=seat, opponent=opponent, model=str(n),
                                checkpoint=f"extend64201/batch2048/step{3323904+2048*n}.pt",
                                base=seed*100 + boards.index(board)*10 + opponents.index(opponent))
                assert all(g[k] == v for k, v in expected.items()) and 0 < g["decisions"] <= 16384
                games.append(g)
            paired.append([g["result"] for g in games])
            print(opponent, n, Counter((g["seat"], g["result"]) for g in games),
                  "median rounds", median(g["round"] for g in games))
            print("open", [sum(g["decisions"] > cap or g["result"] == "open" for g in games)
                           for cap in (4096, 8192, 16384)], "200", sum(g["completed_rounds"] >= 200 for g in games))
            losses = [g for g in games if g["result"] == "loss" and g["reason"] == "hq_capture"]
            print("HQ losses / with HP lead", len(losses),
                  sum(g["position"]["hp"][0] > g["position"]["hp"][1] for g in losses))
            for g in games:
                if g["decisions"] > 4096 or g["result"] != "win":
                    print(g["board"], g["seed"], g["seat"], g["reason"], g["decisions"], g["position"])
        print(Counter(zip(*paired, strict=True)))


if __name__ == "__main__":
    review()
